# Lecture 3 (TTS: A Generative Modeling Perspective): audio examples

The clips played in the lecture slides, linked from each slide with "[link]". Clips taken from other demo pages
(WaveNet, HiFi-GAN, VALL-E, BASE TTS) are linked to their original pages instead and are not copied here.

**All clips are AI-generated.** The reference voice (`reference_15s.wav`, its first 5 s `s1_hook_clone_prompt.wav`)
is itself synthetic, designed from a text description with Qwen3-TTS VoiceDesign. One clip clones a real voice:
`s6_failure_qwen3_base_cv23699312.wav`, from a recording of the Mozilla Common Voice dataset (CC0), whose speakers
donated their recordings for public use. Generated in December 2026 for teaching.

| File | Slide | System |
|---|---|---|
| `reference_15s.wav` | TTS in 2026; Semantic tokens; Acoustic tokens | Qwen3-TTS VoiceDesign (1.7B), from the description "A woman in her thirties with a warm, clear voice and a neutral English accent, speaking at a natural pace." |
| `s1_hook_clone_prompt.wav` | TTS in 2026 | the first 5 s of `reference_15s.wav` |
| `s1_hook_clone_output.wav` | TTS in 2026 | F5-TTS (Y. Chen et al.; weights CC BY-NC 4.0), cloned from the 5 s reference |
| `s1_hook_instruction.wav` | TTS in 2026 | Fish Audio (s3-pro), cloned from the 5 s reference |
| `s1_hook_multilingual.wav` | TTS in 2026 | Fish Audio (s2-pro), cloned from the 5 s reference; English, Spanish, Catalan |
| `s1_onetomany_a_1.wav`, `_a_2.wav` | One-to-many problem 1/3 | Fish Audio (s3-pro), cloned from the 5 s reference |
| `s1_onetomany_a_3.wav`, `s1_onetomany_b_*.wav`, `s1_onetomany_c_*.wav` | One-to-many problem 1/3–3/3 | ElevenLabs (eleven_v3), stock voices |
| `reference_15s_speechtok_rvq1.wav` | Semantic tokens: what is said | `reference_15s.wav` resynthesised from the first SpeechTokenizer codebook only |
| `reference_15s_encodec_cb1.wav`, `_cb2.wav`, `_cb8.wav` | Acoustic tokens: how it sounds | `reference_15s.wav` encoded with EnCodec (24 kHz) and decoded from 1, 2 and 8 codebooks |
| `s5_cosyvoice_clone.wav` | A. Language model + flow matching + vocoder | CosyVoice 2 (0.5B), cloned from the 5 s reference |
| `s5_fish_s2_instruction.wav` | B. Fish Audio S2 (2026) | Fish Audio (s2-pro), with inline instructions |
| `s5_f5_clone.wav` | C. Flow matching, end to end | F5-TTS (Y. Chen et al.; weights CC BY-NC 4.0), cloned from the 5 s reference |
| `s5_pocket.wav` | D. Autoregressive, without tokens | Pocket TTS (Kyutai; CC BY 4.0), cloned from the 5 s reference |
| `s5_qwen_voicedesign.wav` | Start from a text LLM | Qwen3-TTS VoiceDesign (1.7B), voice designed from a text description |
| `s6_dpo_win.wav`, `s6_dpo_lose.wav` | Route 1: preference pairs, DPO - Example | Pocket TTS (Kyutai; CC BY 4.0), two samples of the same text ranked by ASR word errors |
| `s6_dpo_win_zoom.wav`, `s6_dpo_lose_zoom.wav` | the same slide | a 2-second excerpt of each sample |
| `s6_failure_qwen3_base_cv23699312.wav` | Likelihood is not what we want | Qwen3-TTS (base model), the voice cloned from Common Voice clip 23699312 (CC0); text "Construction requires study and observation.": a failure, it starts with a word that is not in the text |
| `s6_before_rl.wav`, `s6_after_rl.wav` | Continuous outputs: where is log p? | Pocket TTS (Kyutai; CC BY 4.0), the public checkpoints `english_2026-10` (before) and `english_2026-10_wer_rl` (after RL with a word-error reward), stock voice "alba", the same text as the DPO example; one chosen pair, an illustration rather than a measurement |

Systems and data: Qwen3-TTS (Qwen Team), Common Voice (Mozilla), Fish Audio (fish.audio), ElevenLabs (elevenlabs.io), SpeechTokenizer (X. Zhang et al.),
EnCodec (A. Défossez et al.), CosyVoice 2 (Z. Du et al.), F5-TTS (Y. Chen et al.), Pocket TTS (Kyutai).
