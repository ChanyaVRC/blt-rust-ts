//! Integrated 500M `BLTModel` (`HashEmbed` + `LocalEncoder` + `LoomFormer` + `LocalDecoder`) with `O(1)` incremental KV caching and intra-patch `GlobalTrunk` skip.

use std::path::Path;
use std::time::Instant;

use blt_bytes::{EOS_BYTE, PAD_BYTE, VOCAB_SIZE, decode_bytes};

use crate::bltw::{BltwError, BltwFile};
use crate::entropy::{
    ByteEntropyModel, DynamicPatcher, EntropyKvCache, PatcherConfig, heuristic_byte_entropies,
    heuristic_step_entropy,
};
use crate::hash_embed::{ByteHashEmbedding, HashEmbedConfig};
use crate::local_codec::{
    LocalCodecConfig, LocalDecoder, LocalDecoderCache, LocalEncoder, LocalEncoderCache,
};
use crate::loomformer::{GlobalTrunkConfig, LoomFormerTrunk, LoomTrunkCache};
use crate::noop_ban::{
    NoopBanFsm, NoopBanMode, StepChoice, find_noop_span_range, pick_min_margin_rollbacks,
    record_step_choice, sample_next_byte_masked,
};
use crate::quant::{BltqFile, QuantMode, WeightReader, ensure_bltq_cache};

/// Full `BLTModel` configuration.
#[derive(Debug, Clone)]
pub struct BltConfig {
    pub hash_embed: HashEmbedConfig,
    pub local_codec: LocalCodecConfig,
    pub global_trunk: GlobalTrunkConfig,
    pub patcher: PatcherConfig,
}

impl Default for BltConfig {
    fn default() -> Self {
        Self::default_500m()
    }
}

impl BltConfig {
    /// Phase 2-6 500M `BLTModel` configuration (`configs/main_500m.yaml`).
    pub fn default_500m() -> Self {
        Self {
            hash_embed: HashEmbedConfig::default_500m(),
            local_codec: LocalCodecConfig::default_500m(),
            global_trunk: GlobalTrunkConfig::default_500m(),
            patcher: PatcherConfig::default(),
        }
    }
}

/// Complete pure-Rust `BLTModel` (`ByteHashEmbedding` + `LocalEncoder` + `LoomFormerTrunk` + `LocalDecoder`).
#[derive(Debug, Clone)]
pub struct BltModel {
    pub cfg: BltConfig,
    pub hash_embed: ByteHashEmbedding,
    pub local_encoder: LocalEncoder,
    pub global_trunk: LoomFormerTrunk,
    pub local_decoder: LocalDecoder,
}

/// Specification for a single autoregressive generation trajectory.
#[derive(Debug, Clone, Copy)]
pub struct CandidateSpec {
    pub max_new_bytes: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub seed: u64,
    pub forbid_pad: bool,
    pub noop_ban: NoopBanMode,
}

impl Default for CandidateSpec {
    fn default() -> Self {
        Self {
            max_new_bytes: 160,
            temperature: 0.0,
            top_p: 0.95,
            seed: 42,
            forbid_pad: true,
            noop_ban: NoopBanMode::Off,
        }
    }
}

/// Result of autoregressive byte generation.
#[derive(Debug, Clone)]
pub struct GenerationResult {
    pub generated_bytes: Vec<u8>,
    pub text: String,
    pub stopped_on_eos: bool,
    pub num_generated_bytes: usize,
    pub prefill_s: f64,
    pub generate_s: f64,
    pub full_steps: usize,
    pub cached_steps: usize,
    pub noop_ban_triggered: bool,
    pub noop_rollbacks: usize,
    pub sum_logprob: f64,
    pub mean_logprob: f64,
}

/// Prefill timing and patch summary.
#[derive(Debug, Clone, Copy)]
pub struct PrefillStats {
    pub prefill_s: f64,
    pub prompt_bytes: usize,
    pub prompt_patches: usize,
}

/// Cloneable incremental inference session (holds all KV caches, open-patch buffer, and completed `proj_global`).
///
/// Prefill the prompt once, then clone `BltSession` for each Best-of-K candidate so prompt prefill is never repeated.
#[derive(Debug, Clone)]
pub struct BltSession {
    pub bytes: Vec<u8>,
    pub patcher: DynamicPatcher,
    pub entropy_cache: Option<EntropyKvCache>,
    pub enc_cache: LocalEncoderCache,
    pub trunk_cache: LoomTrunkCache,
    pub dec_cache: LocalDecoderCache,
    /// `[bos_0, bos_1, proj_0, proj_1, ...]` flat `[num_padded_patches, d_local]`.
    pub padded_proj: Vec<f32>,
    pub num_padded_patches: usize,
    /// `byte_hidden` vectors accumulated for the currently open (incomplete) patch `cur_patch`.
    pub open_patch_hiddens: Vec<f32>,
    pub open_patch_len: usize,
    /// Next-byte Horizon-0 logits `[256]` after the most recently processed byte.
    pub last_logits: Vec<f32>,
    /// Reusable step scratch buffers (zero heap allocations in decode loop).
    hash_concat_buf: Vec<f32>,
    hash_proj_buf: Vec<f32>,
    enc_x_buf: Vec<f32>,
    dec_x_buf: Vec<f32>,
    patch_latent_buf: Vec<f32>,
    global_latent_buf: Vec<f32>,
    proj_global_buf: Vec<f32>,
}

impl BltModel {
    /// Load a 500M (or custom-config) `BLTModel` directly from a `.bltw` archive.
    pub fn load_bltw(path: impl AsRef<Path>, cfg: BltConfig) -> Result<Self, BltwError> {
        let mut archive = BltwFile::open(path)?;
        Self::from_archive(&mut archive, cfg)
    }

    /// Load `BLTModel` with requested [`QuantMode`], auto-building/reusing a sibling `.bltq` cache when quantized.
    pub fn load_quantized(
        bltw_path: impl AsRef<Path>,
        cfg: BltConfig,
        quant: QuantMode,
    ) -> Result<Self, BltwError> {
        match quant {
            QuantMode::Bf16 => Self::load_bltw(bltw_path, cfg),
            QuantMode::Q8 | QuantMode::Q4 => {
                let (bltq_path, _) = ensure_bltq_cache(bltw_path.as_ref(), quant)?;
                let mut archive = BltqFile::open(&bltq_path)?;
                Self::from_archive(&mut archive, cfg)
            }
        }
    }

    pub fn from_archive(
        archive: &mut impl WeightReader,
        cfg: BltConfig,
    ) -> Result<Self, BltwError> {
        assert_eq!(cfg.hash_embed.d_local, cfg.local_codec.d_local);
        assert_eq!(cfg.local_codec.d_global, cfg.global_trunk.d_model);

        let hash_embed = ByteHashEmbedding::from_archive(archive, cfg.hash_embed.clone())?;
        let local_encoder = LocalEncoder::from_archive(archive, cfg.local_codec.clone())?;
        let global_trunk = LoomFormerTrunk::from_archive(archive, cfg.global_trunk.clone())?;
        let local_decoder = LocalDecoder::from_archive(archive, cfg.local_codec.clone())?;
        archive.shrink_staging();

        Ok(Self {
            cfg,
            hash_embed,
            local_encoder,
            global_trunk,
            local_decoder,
        })
    }

    /// Prefill a prompt byte slice, populating a reusable [`BltSession`] and returning Horizon-0 logits for all positions
    /// if `return_all_logits` is true (used by JAX numerical equivalence tests).
    #[allow(clippy::too_many_lines)]
    pub fn prefill_with_logits(
        &self,
        prompt_bytes: &[u8],
        entropy_model: Option<&ByteEntropyModel>,
        extra_byte_capacity: usize,
        return_all_logits: bool,
    ) -> (BltSession, Option<Vec<f32>>) {
        assert!(!prompt_bytes.is_empty(), "prompt_bytes must be non-empty");
        let seq_len = prompt_bytes.len();
        let total_cap = seq_len + extra_byte_capacity;
        let d_local = self.cfg.local_codec.d_local;
        let d_global = self.cfg.local_codec.d_global;

        // 1. Compute per-byte entropies (30M ByteEntropyModel or deterministic heuristic)
        let (entropies, entropy_cache) = if let Some(ent_m) = entropy_model {
            let mut e_cache = EntropyKvCache::new(&ent_m.cfg, total_cap);
            let ents = ent_m.prefill(prompt_bytes, &mut e_cache);
            (ents, Some(e_cache))
        } else {
            (heuristic_byte_entropies(prompt_bytes), None)
        };

        // 2. Dynamic patching
        let mut patcher = DynamicPatcher::new(self.cfg.patcher);
        patcher.patch_ids.reserve(total_cap);
        for (&b, &h) in prompt_bytes.iter().zip(&entropies) {
            patcher.push(b, h);
        }
        let num_patches = patcher.cur_patch.map_or(0, |p| p + 1);
        let num_completed = num_patches.saturating_sub(1);

        // 3. Hash embedding + LocalEncoder prefill
        let mut byte_hidden = self.hash_embed.embed_batch(prompt_bytes);
        let mut enc_cache = LocalEncoderCache::new(&self.cfg.local_codec, total_cap);
        self.local_encoder
            .prefill_bytes(&mut byte_hidden, seq_len, &mut enc_cache);

        // Identify byte ranges for each patch [0..num_patches]
        let mut patch_starts = Vec::with_capacity(num_patches);
        let mut patch_ends = Vec::with_capacity(num_patches);
        let mut cur_p = 0usize;
        patch_starts.push(0usize);
        for (t, &pid) in patcher.patch_ids.iter().enumerate() {
            if pid != cur_p {
                patch_ends.push(t);
                patch_starts.push(t);
                cur_p = pid;
            }
        }
        patch_ends.push(seq_len);

        // 4. Pool ONLY completed patches 0..num_completed (the last patch is still open, and LocalDecoder
        //    only attends to strictly completed patches < patch_ids[t]!)
        let patch_cap = (num_patches + extra_byte_capacity / 2 + 16).max(32);
        let mut trunk_cache = LoomTrunkCache::new(&self.cfg.global_trunk, patch_cap);

        let mut padded_proj = Vec::with_capacity((patch_cap + 2) * d_local);
        padded_proj.extend_from_slice(&self.local_decoder.bos_patches[0]);
        padded_proj.extend_from_slice(&self.local_decoder.bos_patches[1]);

        if num_completed > 0 {
            let mut patch_latents = vec![0.0f32; num_completed * d_global];
            for p in 0..num_completed {
                let s = patch_starts[p];
                let e = patch_ends[p];
                self.local_encoder.patch_pool.pool_one(
                    &byte_hidden[s * d_local..e * d_local],
                    e - s,
                    &mut patch_latents[p * d_global..(p + 1) * d_global],
                    &mut enc_cache.pool_scratch,
                );
            }
            let global_latents =
                self.global_trunk
                    .prefill(&patch_latents, num_completed, &mut trunk_cache);
            let proj_completed = self
                .local_decoder
                .project_global_batch(&global_latents, num_completed);
            padded_proj.extend_from_slice(&proj_completed);
        }
        let num_padded_patches = 2 + num_completed;

        // Save byte_hidden vectors belonging to the open (last) patch so we can pool it when closed.
        let mut open_patch_hiddens = vec![0.0f32; self.cfg.local_codec.max_patch_len * d_local];
        let last_s = patch_starts[num_patches - 1];
        let last_e = patch_ends[num_patches - 1];
        let open_patch_len = last_e - last_s;
        open_patch_hiddens[..open_patch_len * d_local]
            .copy_from_slice(&byte_hidden[last_s * d_local..last_e * d_local]);

        // 5. LocalDecoder prefill
        let mut dec_cache = LocalDecoderCache::new(&self.cfg.local_codec, total_cap);
        let mut last_logits = vec![0.0f32; VOCAB_SIZE];
        let decoded_hidden = self.local_decoder.prefill(
            &byte_hidden,
            seq_len,
            &patcher.patch_ids,
            &padded_proj,
            num_padded_patches,
            &mut dec_cache,
            &mut last_logits,
        );

        let all_logits = if return_all_logits {
            Some(self.local_decoder.logits_h0_batch(&decoded_hidden, seq_len))
        } else {
            None
        };

        let total_hash_dim = self.cfg.hash_embed.ngram_sizes.len() * self.cfg.hash_embed.hash_dim;
        let mut bytes = Vec::with_capacity(total_cap);
        bytes.extend_from_slice(prompt_bytes);

        let session = BltSession {
            bytes,
            patcher,
            entropy_cache,
            enc_cache,
            trunk_cache,
            dec_cache,
            padded_proj,
            num_padded_patches,
            open_patch_hiddens,
            open_patch_len,
            last_logits,
            hash_concat_buf: vec![0.0; total_hash_dim],
            hash_proj_buf: vec![0.0; d_local],
            enc_x_buf: vec![0.0; d_local],
            dec_x_buf: vec![0.0; d_local],
            patch_latent_buf: vec![0.0; d_global],
            global_latent_buf: vec![0.0; d_global],
            proj_global_buf: vec![0.0; d_local],
        };
        (session, all_logits)
    }

    /// Prefill a prompt byte slice into a reusable [`BltSession`].
    pub fn prefill(
        &self,
        prompt_bytes: &[u8],
        entropy_model: Option<&ByteEntropyModel>,
        extra_byte_capacity: usize,
    ) -> BltSession {
        self.prefill_with_logits(prompt_bytes, entropy_model, extra_byte_capacity, false)
            .0
    }

    /// Advance the session by 1 newly appended byte (`O(1)` incremental step).
    ///
    /// Returns `true` if a patch boundary was crossed and `GlobalTrunk` ran for 1 patch,
    /// or `false` if this byte stayed inside the current patch (`GlobalTrunk` skipped!).
    pub fn step(
        &self,
        byte: u8,
        entropy_model: Option<&ByteEntropyModel>,
        session: &mut BltSession,
    ) -> bool {
        let d_local = self.cfg.local_codec.d_local;

        // 1. Score byte entropy & advance entropy KV cache
        let h_t =
            if let (Some(ent_m), Some(e_cache)) = (entropy_model, session.entropy_cache.as_mut()) {
                ent_m.step(byte, e_cache)
            } else {
                let prev_b = *session.bytes.last().unwrap_or(&0);
                heuristic_step_entropy(prev_b, byte)
            };

        // 2. Dynamic patch boundary check
        let (patch_id, started_new_patch) = session.patcher.push(byte, h_t);
        session.bytes.push(byte);

        // 3. If a new patch started, close the previous open patch:
        //    pool 1 patch -> run 24L LoomFormer for 1 patch -> project to d_local!
        if started_new_patch && session.open_patch_len > 0 {
            self.local_encoder.patch_pool.pool_one(
                &session.open_patch_hiddens[..session.open_patch_len * d_local],
                session.open_patch_len,
                &mut session.patch_latent_buf,
                &mut session.enc_cache.pool_scratch,
            );
            self.global_trunk.step(
                &session.patch_latent_buf,
                &mut session.trunk_cache,
                &mut session.global_latent_buf,
            );
            self.local_decoder
                .project_global_one(&session.global_latent_buf, &mut session.proj_global_buf);
            session
                .padded_proj
                .extend_from_slice(&session.proj_global_buf);
            session.num_padded_patches += 1;
            session.open_patch_len = 0;
        }

        // 4. HashEmbed + LocalEncoder 1-byte step
        self.hash_embed.embed_last(
            &session.bytes,
            &mut session.enc_x_buf,
            &mut session.hash_concat_buf,
            &mut session.hash_proj_buf,
        );
        self.local_encoder
            .step_byte(&mut session.enc_x_buf, &mut session.enc_cache);

        // Append byte_hidden to current open patch buffer
        let slot = session.open_patch_len;
        if slot < self.cfg.local_codec.max_patch_len {
            session.open_patch_hiddens[slot * d_local..(slot + 1) * d_local]
                .copy_from_slice(&session.enc_x_buf);
            session.open_patch_len = slot + 1;
        }

        // 5. LocalDecoder 1-byte step (attending strictly to [padded_proj[patch_id], padded_proj[patch_id + 1]])
        let i0 = patch_id.min(session.num_padded_patches - 2);
        let i1 = i0 + 1;
        let prev2 = &session.padded_proj[i0 * d_local..(i0 + 1) * d_local];
        let prev1 = &session.padded_proj[i1 * d_local..(i1 + 1) * d_local];
        self.local_decoder.step_byte(
            &session.enc_x_buf,
            patch_id,
            prev2,
            prev1,
            &mut session.dec_cache,
            &mut session.dec_x_buf,
            &mut session.last_logits,
        );

        started_new_patch
    }

    /// Generate up to `spec.max_new_bytes` starting from an already-prefilled [`BltSession`].
    #[allow(clippy::too_many_lines)]
    pub fn generate_from_session(
        &self,
        session: &mut BltSession,
        entropy_model: Option<&ByteEntropyModel>,
        spec: CandidateSpec,
        prefill_s: f64,
    ) -> GenerationResult {
        let t0 = Instant::now();
        let prompt_len = session.bytes.len();
        let mut rng = SimpleRng::new(spec.seed);
        let mut generated = Vec::with_capacity(spec.max_new_bytes);
        let mut stopped_on_eos = false;
        let mut full_steps = 1usize; // Prefill ran the trunk once
        let mut cached_steps = 0usize;
        let mut noop_ban_triggered = false;
        let mut noop_rollbacks = 0usize;

        let use_fsm_first_pass = spec.noop_ban == NoopBanMode::FsmTerminatorBan;
        let record_choices = matches!(
            spec.noop_ban,
            NoopBanMode::MinMarginRollback | NoopBanMode::RollbackWithFsm
        );
        let mut fsm = use_fsm_first_pass.then(NoopBanFsm::new);
        let mut step_choices: Vec<StepChoice> = if record_choices {
            Vec::with_capacity(spec.max_new_bytes)
        } else {
            Vec::new()
        };
        let mut step_logprobs: Vec<f64> = Vec::with_capacity(spec.max_new_bytes);

        for step_idx in 0..spec.max_new_bytes {
            let next_byte = if let Some(ref f) = fsm {
                let mask = f.forbidden_mask();
                if mask.iter().any(|&b| b) {
                    let raw_top = sample_next_byte(
                        &session.last_logits,
                        spec.temperature,
                        spec.top_p,
                        spec.forbid_pad,
                        &mut rng.clone(),
                    );
                    let chosen = sample_next_byte_masked(
                        &session.last_logits,
                        spec.temperature,
                        spec.top_p,
                        spec.forbid_pad,
                        &mask,
                        &mut rng,
                    );
                    if chosen != raw_top {
                        noop_ban_triggered = true;
                    }
                    chosen
                } else {
                    sample_next_byte(
                        &session.last_logits,
                        spec.temperature,
                        spec.top_p,
                        spec.forbid_pad,
                        &mut rng,
                    )
                }
            } else {
                sample_next_byte(
                    &session.last_logits,
                    spec.temperature,
                    spec.top_p,
                    spec.forbid_pad,
                    &mut rng,
                )
            };

            let lp = byte_log_prob(&session.last_logits, next_byte, spec.forbid_pad);
            step_logprobs.push(lp);

            if record_choices {
                step_choices.push(record_step_choice(
                    &session.last_logits,
                    next_byte,
                    spec.forbid_pad,
                ));
            }
            if next_byte == EOS_BYTE {
                stopped_on_eos = true;
                break;
            }
            generated.push(next_byte);
            if let Some(ref mut f) = fsm {
                f.advance(next_byte);
            }
            // Skip running a final step if we hit max_new_bytes and won't sample another byte.
            if step_idx + 1 < spec.max_new_bytes {
                let ran_trunk = self.step(next_byte, entropy_model, session);
                if ran_trunk {
                    full_steps += 1;
                } else {
                    cached_steps += 1;
                }
            }
        }

        let mut sum_logprob: f64 = step_logprobs.iter().sum();
        let mut lp_count: usize = step_logprobs.len();

        // Strategy B (and B+A): if first pass produced `noop_span`, roll back to the
        // minimum-margin byte position (trying top-2 candidates) and re-decode the suffix.
        if record_choices && let Some(noop) = find_noop_span_range(&generated, stopped_on_eos) {
            let prompt_bytes = session.bytes[..prompt_len].to_vec();
            let candidates = pick_min_margin_rollbacks(&noop, &step_choices, 2);
            let use_fsm_on_retry = spec.noop_ban == NoopBanMode::RollbackWithFsm;
            let mut escaped: Option<(Vec<u8>, bool, f64, usize)> = None;

            for (attempt_idx, cand) in candidates.iter().enumerate() {
                noop_rollbacks += 1;
                let mut prefix_gen = generated[..cand.pos].to_vec();
                prefix_gen.push(cand.alt_byte);
                let remaining = spec.max_new_bytes.saturating_sub(prefix_gen.len());
                let mut retry_sum_lp: f64 = step_logprobs[..cand.pos].iter().sum();
                // Exact alt-byte log-prob from recorded margin relative to chosen byte at `cand.pos`.
                if let Some(&orig_lp) = step_logprobs.get(cand.pos) {
                    retry_sum_lp += orig_lp - f64::from(cand.margin);
                }
                let mut retry_lp_count = cand.pos + 1;

                let mut full_prefix = Vec::with_capacity(prompt_bytes.len() + prefix_gen.len());
                full_prefix.extend_from_slice(&prompt_bytes);
                full_prefix.extend_from_slice(&prefix_gen);

                let mut retry_session = self.prefill(&full_prefix, entropy_model, remaining);
                full_steps += 1;
                let mut retry_rng = SimpleRng::new(
                    spec.seed
                        .wrapping_add(((attempt_idx + 1) as u64).wrapping_mul(1_000_003)),
                );
                let mut retry_fsm = use_fsm_on_retry.then(|| NoopBanFsm::from_prefix(&prefix_gen));
                let mut retry_eos = false;

                for step_idx in 0..remaining {
                    let b = if let Some(ref f) = retry_fsm {
                        let mask = f.forbidden_mask();
                        sample_next_byte_masked(
                            &retry_session.last_logits,
                            spec.temperature,
                            spec.top_p,
                            spec.forbid_pad,
                            &mask,
                            &mut retry_rng,
                        )
                    } else {
                        sample_next_byte(
                            &retry_session.last_logits,
                            spec.temperature,
                            spec.top_p,
                            spec.forbid_pad,
                            &mut retry_rng,
                        )
                    };
                    retry_sum_lp += byte_log_prob(&retry_session.last_logits, b, spec.forbid_pad);
                    retry_lp_count += 1;
                    if b == EOS_BYTE {
                        retry_eos = true;
                        break;
                    }
                    prefix_gen.push(b);
                    if let Some(ref mut f) = retry_fsm {
                        f.advance(b);
                    }
                    if step_idx + 1 < remaining {
                        let ran_trunk = self.step(b, entropy_model, &mut retry_session);
                        if ran_trunk {
                            full_steps += 1;
                        } else {
                            cached_steps += 1;
                        }
                    }
                }

                let still_noop = find_noop_span_range(&prefix_gen, retry_eos).is_some();
                escaped = Some((prefix_gen, retry_eos, retry_sum_lp, retry_lp_count));
                if !still_noop {
                    break;
                }
            }

            if let Some((new_gen, new_eos, new_sum_lp, new_lp_count)) = escaped {
                let still_noop = find_noop_span_range(&new_gen, new_eos).is_some();
                if still_noop && spec.noop_ban == NoopBanMode::RollbackWithFsm {
                    // Final fallback: pure FSM Terminator Ban from prompt.
                    let mut fb_session =
                        self.prefill(&prompt_bytes, entropy_model, spec.max_new_bytes);
                    let fb_spec = CandidateSpec {
                        noop_ban: NoopBanMode::FsmTerminatorBan,
                        ..spec
                    };
                    let fb_res =
                        self.generate_from_session(&mut fb_session, entropy_model, fb_spec, 0.0);
                    generated = fb_res.generated_bytes;
                    stopped_on_eos = fb_res.stopped_on_eos;
                    full_steps += fb_res.full_steps;
                    cached_steps += fb_res.cached_steps;
                    sum_logprob = fb_res.sum_logprob;
                    lp_count = generated.len() + usize::from(stopped_on_eos);
                    noop_ban_triggered = true;
                } else {
                    generated = new_gen;
                    stopped_on_eos = new_eos;
                    sum_logprob = new_sum_lp;
                    lp_count = new_lp_count;
                    noop_ban_triggered = true;
                }
            }
        }

        let generate_s = t0.elapsed().as_secs_f64();
        let text = decode_bytes(&generated, false, true);
        let num_generated_bytes = generated.len();
        let mean_logprob = if lp_count > 0 {
            sum_logprob / (lp_count as f64)
        } else {
            0.0
        };
        GenerationResult {
            generated_bytes: generated,
            text,
            stopped_on_eos,
            num_generated_bytes,
            prefill_s,
            generate_s,
            full_steps,
            cached_steps,
            noop_ban_triggered,
            noop_rollbacks,
            sum_logprob,
            mean_logprob,
        }
    }

    /// Generate a single completion from `prompt_bytes`.
    pub fn generate(
        &self,
        prompt_bytes: &[u8],
        entropy_model: Option<&ByteEntropyModel>,
        spec: CandidateSpec,
    ) -> GenerationResult {
        let t0 = Instant::now();
        let mut session = self.prefill(prompt_bytes, entropy_model, spec.max_new_bytes);
        let prefill_s = t0.elapsed().as_secs_f64();
        self.generate_from_session(&mut session, entropy_model, spec, prefill_s)
    }

    /// Prefill `prompt_bytes` ONCE and run multiple Best-of-K candidates by cloning the compact KV session.
    pub fn generate_candidates(
        &self,
        prompt_bytes: &[u8],
        entropy_model: Option<&ByteEntropyModel>,
        specs: &[CandidateSpec],
    ) -> (PrefillStats, Vec<GenerationResult>) {
        if specs.is_empty() {
            return (
                PrefillStats {
                    prefill_s: 0.0,
                    prompt_bytes: prompt_bytes.len(),
                    prompt_patches: 0,
                },
                Vec::new(),
            );
        }
        let max_extra = specs.iter().map(|s| s.max_new_bytes).max().unwrap_or(160);
        let t0 = Instant::now();
        let base_session = self.prefill(prompt_bytes, entropy_model, max_extra);
        let prefill_s = t0.elapsed().as_secs_f64();
        let stats = PrefillStats {
            prefill_s,
            prompt_bytes: prompt_bytes.len(),
            prompt_patches: base_session.patcher.cur_patch.map_or(0, |p| p + 1),
        };

        let mut results = Vec::with_capacity(specs.len());
        let mut maybe_base = Some(base_session);
        for (idx, &spec) in specs.iter().enumerate() {
            let mut session = if idx + 1 == specs.len() {
                maybe_base.take().expect("base session exists")
            } else {
                maybe_base.as_ref().expect("base session exists").clone()
            };
            let pf_s = if idx == 0 { prefill_s } else { 0.0 };
            results.push(self.generate_from_session(&mut session, entropy_model, spec, pf_s));
        }
        (stats, results)
    }
}

/// Fast deterministic `SplitMix64` PRNG for seeded temperature/top-p sampling.
#[derive(Debug, Clone)]
pub struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    pub const fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Sample next byte from 256-dim logits (`temperature <= 0` => deterministic argmax; else nucleus top-p).
pub fn sample_next_byte(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    forbid_pad: bool,
    rng: &mut SimpleRng,
) -> u8 {
    debug_assert_eq!(logits.len(), VOCAB_SIZE);
    let mut work = [0.0f64; VOCAB_SIZE];
    for (i, &v) in logits.iter().enumerate() {
        work[i] = f64::from(v);
    }
    if forbid_pad {
        work[usize::from(PAD_BYTE)] = f64::NEG_INFINITY;
    }

    let argmax = |arr: &[f64; VOCAB_SIZE]| -> u8 {
        let mut best_idx = 0usize;
        let mut best_val = f64::NEG_INFINITY;
        for (i, &v) in arr.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        best_idx as u8
    };

    if temperature <= 0.0 {
        return argmax(&work);
    }

    let inv_t = 1.0 / f64::from(temperature);
    let mut max_v = f64::NEG_INFINITY;
    for v in &mut work {
        if v.is_finite() {
            *v *= inv_t;
            if *v > max_v {
                max_v = *v;
            }
        }
    }

    let mut probs = [0.0f64; VOCAB_SIZE];
    let mut sum = 0.0f64;
    for (i, &v) in work.iter().enumerate() {
        if v.is_finite() {
            let e = (v - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    if !sum.is_finite() || sum <= 0.0 {
        return argmax(&work);
    }
    for p in &mut probs {
        *p /= sum;
    }

    let mut order: Vec<usize> = (0..VOCAB_SIZE).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));

    let mut kept_sum = 0.0f64;
    let mut keep_count = 0usize;
    let top_p_f64 = f64::from(top_p.clamp(1e-6, 1.0));
    for &tok in &order {
        let p = probs[tok];
        if keep_count > 0 && kept_sum >= top_p_f64 {
            break;
        }
        kept_sum += p;
        keep_count += 1;
    }

    let u = rng.next_f64() * kept_sum;
    let mut acc = 0.0f64;
    for &tok in &order[..keep_count] {
        acc += probs[tok];
        if u <= acc {
            return tok as u8;
        }
    }
    order[keep_count.saturating_sub(1)] as u8
}

/// Compute exact natural log-probability `log softmax(logits)[byte]` with optional `PAD_BYTE` masking.
pub fn byte_log_prob(logits: &[f32], byte: u8, forbid_pad: bool) -> f64 {
    debug_assert_eq!(logits.len(), VOCAB_SIZE);
    let target_idx = usize::from(byte);
    if forbid_pad && byte == PAD_BYTE {
        return -50.0;
    }
    let mut max_v = f64::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        if forbid_pad && i == usize::from(PAD_BYTE) {
            continue;
        }
        let v = f64::from(raw);
        if v.is_finite() && v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return -50.0;
    }
    let mut sum_exp = 0.0f64;
    for (i, &raw) in logits.iter().enumerate() {
        if forbid_pad && i == usize::from(PAD_BYTE) {
            continue;
        }
        let v = f64::from(raw);
        if v.is_finite() {
            sum_exp += (v - max_v).exp();
        }
    }
    if !sum_exp.is_finite() || sum_exp <= 0.0 {
        return -50.0;
    }
    let target_v = f64::from(logits[target_idx]);
    if !target_v.is_finite() {
        return -50.0;
    }
    target_v - (max_v + sum_exp.ln())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_log_prob_computes_exact_log_softmax_and_respects_pad_mask() {
        let mut logits = [-100.0f32; VOCAB_SIZE];
        logits[usize::from(b'a')] = 2.0;
        logits[usize::from(b'b')] = 2.0;
        logits[usize::from(PAD_BYTE)] = 10.0;

        // With forbid_pad = true, PAD_BYTE is excluded so 'a' and 'b' tie at p = 0.5 => ln(0.5)
        let lp_a = byte_log_prob(&logits, b'a', true);
        let lp_b = byte_log_prob(&logits, b'b', true);
        assert!((lp_a - 0.5f64.ln()).abs() < 1e-6, "got {lp_a}");
        assert!((lp_b - 0.5f64.ln()).abs() < 1e-6, "got {lp_b}");
        assert!((byte_log_prob(&logits, PAD_BYTE, true) + 50.0).abs() < 1e-9);

        // With forbid_pad = false, PAD_BYTE dominates so 'a' has logprob ~ -8.0
        let lp_a_unmasked = byte_log_prob(&logits, b'a', false);
        assert!(lp_a_unmasked < -7.5, "expected < -7.5, got {lp_a_unmasked}");

        // Non-finite logits fall back safely to -50.0
        let all_nan = [f32::NAN; VOCAB_SIZE];
        assert!((byte_log_prob(&all_nan, b'a', true) + 50.0).abs() < 1e-9);
        let mut target_nan = [-10.0f32; VOCAB_SIZE];
        target_nan[usize::from(b'a')] = f32::NAN;
        assert!((byte_log_prob(&target_nan, b'a', true) + 50.0).abs() < 1e-9);
        // Mixed finite + NaN ignores NaN without poisoning finite targets
        assert!(byte_log_prob(&target_nan, b'b', true).is_finite());
    }

    #[test]
    fn seeded_sampling_is_reproducible_across_runs_and_temperatures() {
        let mut logits = [-10.0f32; VOCAB_SIZE];
        logits[usize::from(b'x')] = 3.0;
        logits[usize::from(b'y')] = 2.4;
        logits[usize::from(b'z')] = 1.9;

        for temp in [0.0f32, 0.35, 0.55, 0.75] {
            let mut rng1 = SimpleRng::new(12345);
            let mut rng2 = SimpleRng::new(12345);
            let seq1: Vec<u8> = (0..16)
                .map(|_| sample_next_byte(&logits, temp, 0.95, true, &mut rng1))
                .collect();
            let seq2: Vec<u8> = (0..16)
                .map(|_| sample_next_byte(&logits, temp, 0.95, true, &mut rng2))
                .collect();
            assert_eq!(seq1, seq2);
        }
    }
}
