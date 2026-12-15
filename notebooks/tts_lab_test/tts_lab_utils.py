"""Helpers for the TTS lab (ARAP, UPC): the XTTS v2 policy, the Whisper judge, audio playback and downloads.

What you are asked to understand is in the notebook; this file only holds the plumbing (loading models, turning
audio tokens into a waveform, transcribing). Read it if you are curious: it is short.

Notation as in the lecture: x = the input (text and voice), s = a sampled sequence of audio tokens,
log p_θ(s | x) = the sum over tokens of the log-probabilities of the language model (the policy)."""
import os, sys, urllib.request
import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("COQUI_TOS_AGREED", "1")      # XTTS v2 weights: Coqui Public Model License (non-commercial use)
PUBLIC = "https://raw.githubusercontent.com/imatge-upc/arap/main/notebooks/tts_lab_test/"
SR = 24000                                         # XTTS output sample rate


def download(fname):
    "A file of the course repository (reference voices, fallback results), downloaded once."
    if not os.path.exists(fname):
        print("downloading", fname)
        urllib.request.urlretrieve(PUBLIC + fname, fname)
    return fname


def play(wav, sr=SR, label=None):
    "An audio player in the notebook."
    from IPython.display import Audio, display
    if label:
        print(label)
    display(Audio(np.asarray(wav, dtype=np.float32), rate=sr))


def play_row(wavs, labels, sr=SR):
    "Several audio players side by side, each with a label above it."
    from IPython.display import Audio, HTML, display
    cells = "".join(f'<td style="padding:4px 12px 4px 0; vertical-align:top"><div style="font:13px sans-serif">{lab}</div>'
                    f'{Audio(np.asarray(w, dtype=np.float32), rate=sr)._repr_html_()}</td>'
                    for w, lab in zip(wavs, labels))
    display(HTML(f"<table><tr>{cells}</tr></table>"))


# ---- the policy: XTTS v2 -------------------------------------------------------------------------------------------
class XTTSPolicy:
    """XTTS v2 seen as a policy: a GPT that samples audio tokens (about 21.5 per second, one codebook of 1,024 entries)
    given the text and a voice; a HiFi-GAN turns the GPT's hidden states into a 24 kHz waveform."""

    def __init__(self, reference_wav, device="cuda"):
        from TTS.api import TTS
        self.device = device
        self.model = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device).synthesizer.tts_model
        self.gpt = self.model.gpt
        # The voice, computed once from a reference recording (see set_voice):
        #   voice_latents: 32 vectors of 1,024 numbers from the first 6 s, the prefix the GPT reads before the text;
        #   speaker_embedding: 512 numbers from the whole recording, given to the decoder (HiFi-GAN) only.
        with torch.no_grad():
            self.voice_latents, self.speaker_embedding = self.model.get_conditioning_latents(audio_path=[reference_wav])
        self.initial = None

    def text_ids(self, text):
        "Text tokens, exactly as XTTS prepares them (lower case, English)."
        return torch.IntTensor(self.model.tokenizer.encode(text.strip().lower(), lang="en")).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def sample(self, text, n, temperature=1.0):
        """n sequences of audio tokens sampled from the current policy (plain sampling: no top-k, no top-p, no repetition
        penalty, so that the samples really come from p_θ). Returns a list of 1-D tensors (without the stop token)."""
        out = self.gpt.generate(self.voice_latents, self.text_ids(text), num_return_sequences=n, do_sample=True,
                                temperature=temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
                                output_attentions=False)
        stop, seqs = self.gpt.stop_audio_token, []
        for row in out.tolist():
            seqs.append(torch.tensor(row[:row.index(stop)] if stop in row else row, device=self.device))
        return seqs

    def logprob(self, text, tokens):
        """log p_θ(tokens, stop | text, voice): the log-probability of a whole sequence of audio tokens, in one forward
        pass of the GPT ("teacher forcing": at every position the model reads the true previous tokens, as in training),
        along the same path that generation uses. Differentiable with respect to the trainable parameters.
        (In XTTS's code, "mel" means the audio tokens: they are the codes of a VQ-VAE trained on mel spectrograms.)"""
        gpt = self.gpt

        # 1. The prefix: the voice (32 vectors, see __init__), then the text between its start and stop tokens.
        text_tokens = self.text_ids(text)                                                    # [1, n_text]
        text_tokens = F.pad(text_tokens, (1, 0), value=gpt.start_text_token)                 # START_TEXT, text
        text_tokens = F.pad(text_tokens, (0, 1), value=gpt.stop_text_token)                  # START_TEXT, text, STOP_TEXT
        text_vectors = gpt.text_embedding(text_tokens) + gpt.text_pos_embedding(text_tokens)
        prefix = torch.cat([self.voice_latents, text_vectors], dim=1)                        # [1, 32 + n_text + 2, 1024]

        # 2. The audio tokens, shifted by one: the model reads START_AUDIO, s_1, ..., s_T
        #    and must predict                                     s_1, ..., s_T, STOP_AUDIO
        start = torch.tensor([gpt.start_audio_token], device=self.device)
        stop = torch.tensor([gpt.stop_audio_token], device=self.device)
        audio_input = torch.cat([start, tokens])[None]                                       # [1, T + 1]
        audio_target = torch.cat([tokens, stop])[None]                                       # [1, T + 1]
        audio_vectors = gpt.mel_embedding(audio_input) + gpt.mel_pos_embedding(audio_input)  # [1, T + 1, 1024]

        # 3. One forward pass of the transformer on prefix + audio; keep the outputs at the audio positions
        all_vectors = torch.cat([prefix, audio_vectors], dim=1)
        hidden = gpt.gpt(inputs_embeds=all_vectors, return_dict=True).last_hidden_state
        hidden_audio = hidden[:, prefix.shape[1]:]                                           # [1, T + 1, 1024]
        logits = gpt.mel_head(gpt.final_norm(hidden_audio)).float()   # [1, T + 1, 1026]: 1,024 codes + start + stop

        # 4. log π(A_t | S_t): the log-probability of each target token, summed over the sequence
        log_probs = F.log_softmax(logits, dim=-1)                                            # [1, T + 1, 1026]
        log_probs_target = log_probs.gather(-1, audio_target[..., None])                     # [1, T + 1, 1]
        return log_probs_target.sum()

    @torch.no_grad()
    def set_voice(self, wav_path):
        "Clone another voice: recompute the speaker conditioning from a reference recording."
        self.voice_latents, self.speaker_embedding = self.model.get_conditioning_latents(audio_path=[wav_path])

    @torch.no_grad()
    def say(self, text, language="en", temperature=0.75, top_k=50, top_p=0.85, repetition_penalty=5.0):
        """Synthesise text with XTTS's usual sampling options (its defaults shown). Returns the waveform (24 kHz)."""
        out = self.model.inference(text, language, self.voice_latents, self.speaker_embedding,
                                   temperature=temperature, top_k=top_k, top_p=top_p,
                                   repetition_penalty=repetition_penalty)
        return np.asarray(out["wav"], dtype=np.float32)

    @torch.no_grad()
    def generator_logprob(self, text):
        """One sample and its log-probability as the generator itself computed it while sampling (for checking)."""
        out = self.gpt.generate(self.voice_latents, self.text_ids(text), do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                                repetition_penalty=1.0, output_scores=True, return_dict_in_generate=True)
        seq, scores = out[0][0], out[1].scores
        chosen = seq[-len(scores):]
        lp = sum(F.log_softmax(s[0].float(), -1)[c].item() for s, c in zip(scores, chosen))
        tokens = chosen[:-1] if chosen[-1] == self.gpt.stop_audio_token else chosen
        return tokens, lp

    @torch.no_grad()
    def to_audio(self, text, tokens):
        "The waveform of a token sequence: GPT hidden states for these tokens → HiFi-GAN decoder (as XTTS does)."
        ids = self.text_ids(text)
        codes = tokens[None]
        latents = self.gpt(ids, torch.tensor([ids.shape[-1]], device=self.device), codes,
                           torch.tensor([codes.shape[-1] * self.gpt.code_stride_len], device=self.device),
                           cond_latents=self.voice_latents, return_attentions=False, return_latent=True)
        return self.model.hifigan_decoder(latents, g=self.speaker_embedding).cpu().squeeze().numpy()

    def trainable(self, last_blocks=4):
        """Freeze the GPT except its last blocks, final norm and output head; return those parameters. Keeps a copy of
        their initial values (see reset)."""
        for p in self.gpt.parameters():
            p.requires_grad_(False)
        params = [p for blk in self.gpt.gpt.h[-last_blocks:] for p in blk.parameters()]
        params += list(self.gpt.final_norm.parameters()) + list(self.gpt.mel_head.parameters())
        for p in params:
            p.requires_grad_(True)
        self.initial = [p.detach().clone() for p in params]
        self.params = params
        return params

    @torch.no_grad()
    def reset(self):
        "Back to the pre-trained model (undo the training; nothing to do if it was never trained)."
        if self.initial is None:
            return
        for p, p0 in zip(self.params, self.initial):
            p.copy_(p0)


# ---- the judge: Whisper ---------------------------------------------------------------------------------------------
class Whisper:
    """Speech recognition (Whisper large-v3-turbo) and WER after Whisper's own text normalisation (numbers, punctuation,
    case), as in POE."""

    def __init__(self, device="cuda"):
        import warnings
        from transformers import pipeline, logging
        logging.set_verbosity_error()                      # deprecation notices of the ASR pipeline: not for us
        warnings.filterwarnings("ignore", module="transformers")
        self.asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo",
                            torch_dtype=torch.float16, device=device)
        self.norm = self.asr.tokenizer.normalize

    def transcribe(self, wav, sr=SR):
        import librosa
        x = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
        return self.asr({"raw": x, "sampling_rate": 16000})["text"].strip()

    def wer(self, wav, text, sr=SR):
        import jiwer
        hyp = self.transcribe(wav, sr)
        return jiwer.wer(self.norm(text), self.norm(hyp)), hyp


# ---- audio in and out ------------------------------------------------------------------------------------------------
def logmel(wav, sr=SR):
    "80-band log-mel spectrogram, 10 ms hop (about 100 frames per second), in dB (maximum 0)."
    import librosa
    m = librosa.feature.melspectrogram(y=np.asarray(wav, dtype=np.float32), sr=sr, n_fft=1024,
                                       hop_length=sr // 100, n_mels=80)
    return librosa.power_to_db(m, ref=np.max, top_db=80)


def show(wav, sr=SR, title=None):
    "Waveform on top, its mel spectrogram below, time-aligned (lecture: 'The intermediate representation')."
    import matplotlib.pyplot as plt
    wav = np.asarray(wav, dtype=np.float32)
    t = np.arange(len(wav)) / sr
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
    a1.plot(t, wav, lw=0.4, color="#0070C0"); a1.set_yticks([]); a1.set_title(title or "")
    a2.imshow(logmel(wav, sr), origin="lower", aspect="auto", cmap="magma", extent=(0, len(wav) / sr, 0, 80))
    a2.set_xlabel("time (s)"); a2.set_ylabel("mel band")
    plt.tight_layout(); plt.show()


def show_mels(wavs, sr=SR, seconds=None, top_db=60):
    """Mel spectrograms of several waveforms, one above the other: {label: waveform}. seconds: only the first seconds
    (zoom); top_db: dynamic range shown (smaller = more contrast)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(wavs), 1, figsize=(9, 1.9 * len(wavs)), sharex=True)
    for ax, (label, w) in zip(np.atleast_1d(axs), wavs.items()):
        w = np.asarray(w)[: int(seconds * sr)] if seconds else np.asarray(w)
        m = logmel(w, sr)
        m = np.maximum(m, m.max() - top_db)
        ax.imshow(m, origin="lower", aspect="auto", cmap="magma", extent=(0, len(w) / sr, 0, 80))
        ax.set_ylabel("mel"); ax.set_title(label, fontsize=10, loc="left")
    np.atleast_1d(axs)[-1].set_xlabel("time (s)")
    plt.tight_layout(); plt.show()


def load(path, sr=SR):
    "A recording as a float waveform at sample rate sr (mono)."
    import librosa
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y.astype(np.float32)


def save(path, wav, sr=SR):
    import soundfile as sf
    sf.write(path, np.asarray(wav, dtype=np.float32), sr)


_RECORD_JS = """
async function recordAudio(seconds, text) {
  const info = document.createElement("div");
  info.style = "font: 15px sans-serif; padding: 6px 4px 0 4px; max-width: 46em";
  info.innerHTML = "Read this text aloud, <b>fluently, at your normal pace</b>, and keep reading until the recording " +
                   "stops (" + seconds + " s). Start <b>as soon as</b> the red dot appears, with nothing before it.<br><i>" + text + "</i>";
  const box = document.createElement("div");
  box.style = "font: 16px sans-serif; padding: 4px 4px 8px 4px";
  document.body.appendChild(info);
  document.body.appendChild(box);
  box.textContent = "⏳ Waiting for microphone permission (allow it in the Colab and/or browser pop-up)…";
  // The first request can fail while a permission dialog is still open (Colab asks first, then the browser):
  // keep asking every second, for up to a minute, instead of failing at once.
  let stream = null;
  for (let i = 0; i < 60 && stream === null; i++) {
    try {
      stream = await navigator.mediaDevices.getUserMedia({audio: true});
    } catch (e) {
      if (e.name !== "NotAllowedError" || i === 59) throw e;
      box.textContent = "⏳ Allow the microphone (Colab and/or browser pop-up)… " + (59 - i) + " s";
      await new Promise(r => setTimeout(r, 1000));
    }
  }
  // the microphone is open: a short countdown, so that the recording starts when the student is ready to read
  for (let c = 5; c > 0; c--) {
    box.innerHTML = '<b style="color:#c00">Get ready</b>: the recording starts in <b style="color:#c00">' + c +
                    ' s</b> (read the text above as soon as it does)';
    await new Promise(r => setTimeout(r, 1000));
  }
  const rec = new MediaRecorder(stream); const chunks = [];
  rec.ondataavailable = e => chunks.push(e.data);
  rec.start();
  for (let s = seconds; s > 0; s--) {
    box.innerHTML = '<b style="color:#c00">● Recording</b>: speak now, ' + s + ' s left';
    await new Promise(r => setTimeout(r, 1000));
  }
  rec.stop();
  await new Promise(r => rec.onstop = r);
  stream.getTracks().forEach(t => t.stop());
  box.textContent = "✔ Recording finished";
  const bytes = new Uint8Array(await new Blob(chunks).arrayBuffer());
  let s = ""; for (let i = 0; i < bytes.length; i++) s += String.fromCharCode(bytes[i]);
  return btoa(s);
}
"""


# the text to read; the same text is shown in section 0.1 of the notebook (part0_setup.py)
READ_TEXT = ("Every morning I take the train to the university. I usually read the news, check my messages and think "
             "about what I need to do that day. Today we are testing whether a computer can copy my voice from just a "
             "few seconds of speech.")

_ASK_JS = """
async function askMicrophone() {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
    stream.getTracks().forEach(t => t.stop());
    return "ok";
  } catch (e) { return e.name; }
}
"""


KAGGLE = "KAGGLE_KERNEL_RUN_TYPE" in os.environ
_upload_box = [None]


def prepare_voice(mode):
    """The cell before get_voice. "record" (Colab): ask for the microphone. "upload" outside Colab (Kaggle): show an
    upload button; choose the file, then run the next cell. Other modes: nothing to do."""
    if mode == "record":
        return ask_microphone()
    if mode == "upload" and "google.colab" not in sys.modules:
        import ipywidgets as widgets
        from IPython.display import display
        _upload_box[0] = widgets.FileUpload(accept="audio/*", multiple=False, description="Choose a file")
        display(_upload_box[0])
        print("Choose your recording (wav, mp3, m4a...), wait until the button shows (1), then run the next cell.")


def ask_microphone():
    """Ask the browser for the microphone, before recording. In Colab, a permission granted in a pop-up only takes effect
    for cells run AFTER accepting it: run this cell, accept, then run the next cell (which records)."""
    if "google.colab" not in sys.modules:
        print("Not in Colab: recording works only in Colab. Record on your computer or phone and use MODE = \"upload\", "
              "or use MODE = \"example\".")
        return False
    from google.colab import output
    from IPython.display import Javascript, display
    display(Javascript(_ASK_JS))
    if output.eval_js("askMicrophone()") == "ok":
        print("Microphone OK: run the next cell to record.")
        return True
    print("Accept the permission pop-up (\"This cell is requesting browser permissions → Microphone\"; if the browser asks "
          "too, allow it), then run the NEXT cell to record. If no pop-up appeared: Chrome → icon left of the address bar "
          "→ Site settings → Microphone: Allow; macOS → System Settings → Privacy & Security → Microphone → your browser.")
    return False


def record(path="my_voice.wav", seconds=10):
    """Record from the browser's microphone (Colab only). The recording stays in your Colab session."""
    import base64, subprocess
    from google.colab import output
    from IPython.display import Javascript, display
    display(Javascript(_RECORD_JS))
    try:
        data = base64.b64decode(output.eval_js(f"recordAudio({seconds}, {READ_TEXT!r})"))
    except Exception as e:
        if "NotAllowed" in str(e) or "Permission" in str(e):
            raise RuntimeError(
                "The browser did not get access to the microphone. Allow it and run the cell again:\n"
                "  - Chrome: icon at the left of the address bar → Site settings → Microphone: Allow, then reload;\n"
                "  - macOS: System Settings → Privacy & Security → Microphone → enable your browser.\n"
                'Or set MODE = "upload" (a recording from your computer) or MODE = "example".') from None
        raise
    open("_rec.webm", "wb").write(data)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "_rec.webm", "-ac", "1", "-ar", str(SR), path], check=True)
    print("saved", path)
    return path


def get_voice(path="my_voice.wav", mode="record", seconds=12, example="ref_voice_long.wav", min_seconds=None):
    """The reference voice for the lab. mode: "record" (record now, Colab only), "upload" (a file from your computer),
    "example" (a recording of a speaker of the CMU ARCTIC database) or "keep" (the file already recorded in this
    session).
    Your own recordings are trimmed (silence at the start and the end). Checks that the recording is not silent and,
    with min_seconds, long enough; plays and shows it, and returns it (24 kHz)."""
    import shutil
    if mode == "record":
        record(path, seconds)
    elif mode == "upload":
        upload(path)
    elif mode in ("example", "provided"):
        shutil.copy(download(example), path)
    elif not os.path.exists(path):
        raise FileNotFoundError(f'{path} does not exist (a new session?): use MODE = "record", "upload" (for example the '
                                f'copy you downloaded) or "example"')
    wav = load(path)
    if mode in ("record", "upload"):                   # silence before you start and after you stop: not your voice
        import librosa
        wav, _ = librosa.effects.trim(wav, top_db=35)
        save(path, wav)
    if np.sqrt(np.mean(wav ** 2)) < 0.003:
        raise ValueError("The recording is (almost) silent: check the microphone and run the cell again "
                         '(MODE = "record"), or use MODE = "upload" or "example".')
    if min_seconds is None and mode in ("record", "upload"):
        min_seconds = 9                                # Part 2: a prompt of up to 6 s + 3 s held out
    if min_seconds and len(wav) < min_seconds * SR:
        raise ValueError(f"Only {len(wav) / SR:.1f} s of speech; this part needs at least {min_seconds} s. Record again, "
                         "and keep reading until the recording stops.")
    print(f"{path}: {len(wav) / SR:.1f} s")
    play(wav)
    show(wav, title="your reference voice: waveform and mel spectrogram")
    return wav


def upload(path="my_voice.wav"):
    """Upload a recording (wav, mp3, m4a...) from your computer; it is converted to wav. Colab: a file dialog. Elsewhere
    (Kaggle): the file chosen with the button of prepare_voice("upload"), in the previous cell."""
    import shutil, subprocess
    if "google.colab" in sys.modules:
        from google.colab import files
        name = next(iter(files.upload()))
    else:
        box = _upload_box[0]
        value = box.value if box is not None else ()
        if not value:
            raise RuntimeError("No file chosen: run the previous cell, choose your recording with its button, then run "
                               "this cell.")
        item = value[0] if isinstance(value, (tuple, list)) else next(iter(value.values()))   # ipywidgets 8 / 7
        name = "_upload_" + (item["name"] if "name" in item else item["metadata"]["name"])
        open(name, "wb").write(bytes(item["content"]))
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", name, "-ac", "1", "-ar", str(SR), path], check=True)
    else:
        save(path, load(name))
    return path


def save_to_computer(path="my_voice.wav"):
    """Download a file of the session to your computer: the session's files are deleted when the runtime ends. Next
    time, upload it again with MODE = "upload"."""
    if "google.colab" in sys.modules:
        from google.colab import files
        files.download(path)
    elif KAGGLE:
        from IPython.display import FileLink, display
        print(f"Kaggle: {path} is in the Output panel (right side, /kaggle/working), or use this link:")
        display(FileLink(path))
    else:
        print(f"{path} is in the folder of this notebook:", os.path.abspath(path))


# ---- codec tokens: Mimi ----------------------------------------------------------------------------------------------
class Mimi:
    """Mimi (Kyutai, 2024), the neural codec of the lecture ("Tokens designed for language models"): 24 kHz audio →
    12.5 frames per second, up to 32 codebooks of 2,048 entries per frame. Codebook 1 is semantic (distilled from WavLM),
    codebooks 2–32 are acoustic, a residual vector quantiser."""

    def __init__(self, device="cuda"):
        from transformers import MimiModel, AutoFeatureExtractor
        self.fe = AutoFeatureExtractor.from_pretrained("kyutai/mimi")
        self.model = MimiModel.from_pretrained("kyutai/mimi").to(device).eval()
        self.device, self.sr = device, self.fe.sampling_rate

    def _inputs(self, wav):
        return self.fe(raw_audio=wav, sampling_rate=self.sr, return_tensors="pt")["input_values"].to(self.device)

    @torch.no_grad()
    def encode(self, wav, n_codebooks=32):
        "Codes [n_codebooks, frames] for a 24 kHz waveform."
        return self.model.encode(self._inputs(wav), num_quantizers=n_codebooks).audio_codes[0]

    @torch.no_grad()
    def decode(self, codes):
        "Waveform from codes [K, frames], using the first K codebooks only."
        return self.model.decode(codes[None])[0][0, 0].cpu().numpy()

    @torch.no_grad()
    def encoder_output(self, wav):
        """The encoder output that both quantisers read: [frames, 512], 12.5 frames per second
        (conv encoder → encoder transformer → downsampling ÷2)."""
        m = self.model
        emb = m.encoder(self._inputs(wav))
        emb = m.encoder_transformer(emb.transpose(1, 2))[0].transpose(1, 2)
        return m.downsample(emb)[0].T

    @torch.no_grad()
    def acoustic_latent(self, h):
        """The vector the acoustic quantiser receives, one per frame: the encoder output h [frames, 512] projected to
        [frames, 256]. Codebooks 2–32 quantise it residually."""
        aq = self.model.quantizer.acoustic_residual_vector_quantizer
        return aq.input_proj(h.T[None])[0].T

    @torch.no_grad()
    def semantic_latent(self, h):
        """The vector the semantic quantiser receives: the same encoder output h, projected with another matrix to
        [frames, 256]. Codebook 1 quantises it in one step."""
        sq = self.model.quantizer.semantic_residual_vector_quantizer
        return sq.input_proj(h.T[None])[0].T

    def acoustic_codebook(self, k):
        "The k-th acoustic codebook (k = 0 for codebook 2 of Mimi): a [2048, 256] tensor of entries."
        return self.model.quantizer.acoustic_residual_vector_quantizer.layers[k].codebook.embed


# ---- speaker similarity: ECAPA ---------------------------------------------------------------------------------------
class SpeakerSim:
    """Speaker similarity: cosine between ECAPA-TDNN speaker embeddings (SpeechBrain, trained on VoxCeleb).
    1 = same direction; for the voices tested while preparing the lab: same speaker ≈ 0.7, another woman ≈ 0.2."""

    def __init__(self, device="cuda"):
        from speechbrain.inference.speaker import EncoderClassifier
        self.enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir="ecapa",
                                                  run_opts={"device": "cuda:0" if device == "cuda" else device})

    @torch.no_grad()
    def embed(self, wav, sr=SR):
        import librosa
        x = librosa.resample(np.asarray(wav, dtype=np.float32), orig_sr=sr, target_sr=16000)
        e = self.enc.encode_batch(torch.tensor(x)[None]).squeeze()
        return F.normalize(e.float(), dim=-1)

    def __call__(self, a, b, sr_a=SR, sr_b=SR):
        return float(self.embed(a, sr_a) @ self.embed(b, sr_b))
