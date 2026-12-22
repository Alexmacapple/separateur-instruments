"""Tests de l'atelier DeFormer Studio, exécutés sur le code réel du notebook.

La cellule est chargée sur CPU, sans Colab ni GPU, avec un petit modèle DeFormer
aux poids aléatoires. Ces tests ne prouvent ni la qualité audio, ni la vitesse,
ni la tenue en VRAM : ces points se mesurent dans Colab.
"""

import asyncio
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest
import soundfile as sf
import torch

NOTEBOOK = Path(
    os.environ.get(
        "STUDIO_NOTEBOOK", Path(__file__).parents[1] / "separateur-instruments-et-voix.ipynb"
    )
)
MP3 = "MP3 320 kbps — léger, idéal pour écouter et partager"
FLAC = "FLAC — sans perte, plus compact que le WAV"
WAV = "WAV 24-bit — qualité studio sans perte"
ISOLATE = "Isoler guitare acoustique / ukulélé"
KARAOKE = "Créer un playback / karaoké (sans voix)"
ALL_STEMS = "Extraire les 12 instruments séparés"
MODEL = "DeFormer-S — Rapide (46,0 M)"
KEEP_SR = "Conserver celle du fichier"


def cell_source():
    return "".join(
        json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][1]["source"]
    )


@pytest.fixture(scope="session")
def tiny_model():
    from deformer.model import DeFormer, DeFormerConfig

    torch.manual_seed(0)
    return DeFormer(
        DeFormerConfig(dims=[4, 16, 32], slot_width=32, n_demix_layers=1)
    ).eval()


def load_source(source, path, scope=None):
    """Charge du code du notebook comme un module ordinaire et renvoie ses variables."""
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    vars(module).update({k: v for k, v in (scope or {}).items() if not k.startswith("__")})
    spec.loader.exec_module(module)
    return vars(module)


@pytest.fixture
def studio(tmp_path, monkeypatch, tiny_model):
    source = cell_source().replace("autoriser_cpu = False", "autoriser_cpu = True")
    source = source.split("# --- Démarrage ---")[0]
    source = source.replace("/content/", f"{tmp_path}/content/")
    drive_root = tmp_path / "content/drive/MyDrive"
    drive_root.mkdir(parents=True)
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda *_a, **_k: None)
    for name in ("GRADIO_TEMP_DIR", "GRADIO_ANALYTICS_ENABLED", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "")  # la cellule les écrit ; pytest les rend ensuite
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    monkeypatch.setitem(sys.modules, "google.colab.drive", colab.drive)
    scope = load_source(source, tmp_path / "studio.py")
    scope["ensure_model"] = lambda *_a, **_k: (tiny_model, "tiny", "")
    return types.SimpleNamespace(g=scope, tmp=tmp_path, drive=drive_root)


def tone(path, sr=44100, seconds=1.0, freq=440, channels=2):
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq}:duration={seconds}:sample_rate={sr}",
            "-ac",
            str(channels),
            str(path),
        ],
        check=True,
    )
    return str(path)


def upload(s, path, start=0, end=0):
    return s.g["on_file_uploaded"](path, ISOLATE, [], MODEL, 0.5, start, end)


def separate(s, preset=ISOLATE, start=0, end=0, sr_mode=KEEP_SR, low_vram=True):
    s.g["run_separation"](preset, [], MODEL, "", True, 0.5, 1, low_vram, "float32", start, end, sr_mode)


def audio_files(folder):
    return sorted(
        p.name for p in Path(folder).rglob("*") if p.suffix in {".wav", ".mp3", ".flac"}
    )


# --- Pertes et confusions de fichiers -------------------------------------------------


@pytest.mark.parametrize("second", [MP3, FLAC])
def test_export_drive_conserve_le_wav_deja_enregistre(studio, second):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    studio.g["run_save_drive"](WAV, True, False, "")
    wav = next(studio.drive.rglob("*.wav"))
    before = wav.read_bytes()
    studio.g["run_save_drive"](second, True, False, "")
    assert wav.exists() and wav.read_bytes() == before
    assert len(audio_files(studio.drive)) == 2


def test_changer_de_morceau_invalide_les_anciennes_pistes(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    upload(studio, tone(studio.tmp / "b.wav", sr=48000))
    with pytest.raises(Exception, match="séparation"):
        studio.g["run_export"](MP3, True, False, False)


def test_depot_pendant_un_calcul_garde_nom_et_frequence_du_morceau_traite(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    real = studio.g["separate_low_vram"]

    def swap(*args, **kwargs):
        upload(studio, tone(studio.tmp / "b.wav", sr=48000))
        return real(*args, **kwargs)

    studio.g["separate_low_vram"] = swap
    separate(studio)
    studio.g["run_export"](WAV, True, False, False)
    out = list((studio.tmp / "content/deformer_studio/exports").rglob("*.wav"))
    assert [p.name for p in out] == ["a-ac_guitar.wav"]
    assert sf.info(out[0]).samplerate == 44100


def test_fichier_illisible_message_francais_et_ancien_morceau_oublie(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    other = tone(studio.tmp / "b.wav")
    real_run = subprocess.run

    def broken(cmd, *args, **kwargs):
        if cmd[0] == "ffmpeg":
            raise subprocess.CalledProcessError(1, cmd)
        return real_run(cmd, *args, **kwargs)

    studio.g["subprocess"] = types.SimpleNamespace(
        run=broken, CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired
    )
    summary = upload(studio, other)[0]
    assert "b.wav" in summary and "CalledProcessError" not in summary
    assert studio.g["STUDIO_STATE"]["source_wav"] is None


# --- Google Drive ---------------------------------------------------------------------


@pytest.mark.parametrize("folder", ["../dehors", "/etc/dehors", "Musique/../../dehors"])
def test_drive_refuse_une_destination_hors_de_mydrive(studio, folder):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    with pytest.raises(Exception, match="dossier"):
        studio.g["run_save_drive"](MP3, True, False, folder)
    assert not (studio.tmp / "content/drive/dehors").exists()


def test_drive_accepte_un_simple_nom_de_dossier(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    studio.g["run_save_drive"](MP3, True, False, "Musique/Pistes")
    assert audio_files(studio.drive / "Musique/Pistes") == ["a-ac_guitar.mp3"]


def test_drive_non_connecte_explique_quoi_faire(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    studio.drive.rmdir()
    with pytest.raises(Exception, match="connecter_google_drive"):
        studio.g["run_save_drive"](MP3, True, False, "")


# --- Contenu des exports et du mix ----------------------------------------------------


def test_les_pistes_faibles_sont_exportees(studio):
    stats = studio.g["audio_stats"]
    assert stats(torch.full((2, 44100), 10 ** (-50 / 20)))["active"]
    assert not stats(torch.zeros(2, 44100))["active"]


def test_residu_apres_playback_n_est_pas_un_silence(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio, KARAOKE)
    mode = "Écouter le résidu du modèle (original − somme des pistes extraites)"
    data, _ = sf.read(studio.g["run_custom_mix"](mode, [], "residu")[1]["value"])
    assert abs(data).max() > 1e-3


def test_nom_de_mix_avec_barre_oblique(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    label = studio.g["STEM_LABELS"]["ac_guitar"]
    result = studio.g["run_custom_mix"](
        "Additionner les pistes sélectionnées", [label], "../essai/1"
    )
    path = Path(result[1]["value"])
    assert path.exists() and path.parent.parent == studio.tmp / "content/deformer_studio/exports"


def test_valeurs_invalides_signalees(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    studio.g["separate_low_vram"] = lambda *a, **k: {
        "ac_guitar": torch.full((2, 44100), float("nan"))
    }
    with pytest.raises(Exception, match="(?i)précision"):
        separate(studio)


# --- Lecture du fichier et de l'extrait -----------------------------------------------


def test_video_a_deux_pistes_audio_utilise_la_premiere(studio):
    mkv = studio.tmp / "deux.mkv"
    first = tone(studio.tmp / "mono.wav", freq=440, channels=1)
    second = tone(studio.tmp / "stereo.wav", freq=880, channels=2)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", first, "-i", second, "-map", "0:a", "-map", "1:a", "-c", "copy",
         "-disposition:a:0", "0", "-disposition:a:1", "default", str(mkv)],
        check=True,
    )
    upload(studio, str(mkv))
    data, sr = sf.read(studio.g["STUDIO_STATE"]["source_wav"])
    peak = (
        torch.fft.rfft(torch.tensor(data[:, 0])).abs().argmax().item() * sr / len(data)
    )
    assert abs(peak - 440) < 5


@pytest.mark.parametrize("reloaded", [True, False])
def test_changer_la_frequence_garde_le_morceau_et_les_pistes(studio, reloaded):
    """Après un rechargement, le champ de dépôt est vide : rien de ce qui en dépend ne doit s'exécuter."""
    g, path = studio.g, tone(studio.tmp / "a.wav")
    upload(studio, path)
    separate(studio)
    for event in [f for f in g["demo"].fns.values() if (g["sr_dropdown"]._id, "change") in f.targets]:
        event.fn(*[{g["upload_file"]._id: None if reloaded else path, g["sr_dropdown"]._id: "48000 Hz"}.get(c._id, c.value) for c in event.inputs])
    assert g["STUDIO_STATE"]["source_wav"] and list(g["STUDIO_STATE"]["tracks"]) == ["ac_guitar"]


def test_le_bouton_de_calcul_transmet_la_frequence(studio):
    g = studio.g
    start = next(f for f in g["demo"].fns.values() if (g["run_btn"]._id, "click") in f.targets)
    assert start.inputs[-1] is g["sr_dropdown"]


@pytest.mark.parametrize("start,end", [(50, 20), (180, 240), (200, 0)])
def test_extrait_impossible_refuse_avant_chargement_du_modele(studio, start, end):
    studio.g["STUDIO_STATE"].update(source_duration=120.0)
    assert "Prêt" not in studio.g["build_estimate_markdown"](
        ISOLATE, [], MODEL, 0.5, start, end
    )
    upload(studio, tone(studio.tmp / "a.wav"))
    loaded = []
    studio.g["ensure_model"] = lambda *a, **k: loaded.append(1)
    with pytest.raises(Exception, match="(?i)extrait"):
        separate(studio, start=start, end=end)
    assert not loaded


def test_extrait_valide(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=3))
    separate(studio, start=1, end=2)
    assert studio.g["STUDIO_STATE"]["tracks"]["ac_guitar"]["wav"].shape[-1] == 44100


# --- Interface ------------------------------------------------------------------------


def test_aucun_bouton_ne_depend_du_flux_de_gradio(studio):
    """Le proxy de Colab retient ce flux : un résultat prêt côté serveur peut ne jamais atteindre la page."""
    dependencies = studio.g["demo"].config["dependencies"]
    assert dependencies and all(d["queue"] is False for d in dependencies)
    tick = next(d for d in dependencies if d["api_name"] == "poll_job")
    assert len(tick["outputs"]) == 3 + studio.g["RESULT_OUTPUT_COUNT"]


@pytest.mark.parametrize(
    ("name", "args", "expected"),
    [
        ("start_separation", None, "déjà en cours"),
        ("run_export", ("MP3", True, True, True), "Lancez d'abord une séparation"),
        ("run_save_drive", ("MP3", True, True, "x"), "Lancez d'abord une séparation"),
        ("run_custom_mix", ("Additionner", [], "x"), "Lancez d'abord une séparation"),
    ],
)
def test_le_message_d_erreur_arrive_dans_la_page(studio, name, args, expected):
    """Hors du flux, Gradio n'affiche que « Erreur » : le texte doit revenir comme un résultat ordinaire."""
    wired = next(f for f in studio.g["demo"].fns.values() if f.api_name == name)
    if name == "start_separation":
        studio.g["JOB"]["running"] = True
        args = (ISOLATE, [], MODEL, "", True, 0.5, 1, True, "float32", 0, 0)
    try:
        result = wired.fn(*args)
    finally:
        studio.g["JOB"]["running"] = False
    result = result if isinstance(result, tuple) else (result,)
    assert len(result) == len(wired.outputs)
    assert any(isinstance(r, str) and expected in r for r in result)


def start_and_wait(s, on_poll=lambda text: None):
    s.g["start_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "float32", 0, 0, KEEP_SR)
    for _ in range(3000):
        text, timer, stop, *updates = s.g["poll_job"]()
        assert stop.visible is timer.active  # bouton d'arrêt présent seulement pendant un calcul
        on_poll(text)
        if not timer.active:
            return text, updates
        time.sleep(0.02)
    raise AssertionError("calcul jamais terminé")


def test_la_page_recoit_la_progression_puis_le_resultat(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=9))
    seen = []
    text, updates = start_and_wait(studio, seen.append)
    assert any("Fenêtre" in t for t in seen)
    assert "Terminé" in text and updates[0]["visible"] is True and "a" in updates[1]


def test_la_page_repond_avant_que_le_modele_accapare_le_serveur(studio):
    """Préparer le modèle M bloque Python 35 s : la réponse au clic doit partir avant."""
    upload(studio, tone(studio.tmp / "a.wav"))
    real, begun = studio.g["ensure_model"], []
    studio.g["ensure_model"] = lambda *a: begun.append(time.monotonic()) or real(*a)
    clicked = time.monotonic()
    assert "Terminé" in start_and_wait(studio)[0]
    assert begun[0] - clicked >= 0.5


def test_arret_demande_interrompt_le_calcul(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=40))
    text, _ = start_and_wait(studio, lambda t: "Fenêtre" in t and studio.g["request_stop"]())
    assert "arrêté" in text and not studio.g["STUDIO_STATE"]["tracks"]
    upload(studio, tone(studio.tmp / "b.wav"))
    text, _ = start_and_wait(studio)  # une demande d'arrêt passée ne bloque pas le calcul suivant
    assert "Terminé" in text


def test_echec_du_calcul_affiche_et_atelier_reutilisable(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    real = studio.g["separate_low_vram"]
    studio.g["separate_low_vram"] = lambda *a, **k: {"ac_guitar": torch.full((2, 44100), float("nan"))}
    assert "précision" in start_and_wait(studio)[0]
    studio.g["separate_low_vram"] = real
    assert "Terminé" in start_and_wait(studio)[0]


def test_la_page_servie_se_declare_en_francais(studio):
    """Gradio sert lang="en" : Chrome « traduit » alors l'atelier et réécrit ses textes et ses boutons."""
    from urllib.request import urlopen

    demo = studio.g["demo"]
    _, url, _ = demo.launch(prevent_thread_lock=True, quiet=True, app_kwargs=studio.g["APP_KWARGS"])
    try:
        html = urlopen(url, timeout=20).read().decode()
    finally:
        demo.close()
    assert re.search(r'<html\s+lang="fr"', html)
    assert "DeFormer Studio" in html and html.rstrip().endswith("</html>")
    # Le proxy de Colab perd parfois un fichier : la page doit alors se recharger au lieu de rester blanche.
    assert html.count('set("essai"') == 1 and html.index('set("essai"') < html.index("</head>")
    assert '"app_kwargs": APP_KWARGS' in cell_source()


def test_les_fichiers_sont_servis_a_l_adresse_du_proxy_colab(studio):
    """Sans adresse explicite, Gradio renvoie un nom d'hôte interne à Google, injoignable du navigateur."""
    from fastapi import Request
    from gradio.route_utils import get_root_url

    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "query_string": b"",
            "scheme": "http",
            "server": ("gpu-l4.internal", 8007),
            "headers": [(b"host", b"gpu-l4.internal:8007")],
        }
    )
    proxy = "https://7860-gpu-l4.prod.r.colab.dev/"
    assert "internal" in get_root_url(request, "/", None)
    sys.modules["google.colab"].output = types.SimpleNamespace(
        eval_js=lambda *_a, **_k: proxy
    )
    sys.modules["google.colab.output"] = sys.modules["google.colab"].output
    try:
        root = studio.g["colab_root_path"](7860)
    finally:
        del sys.modules["google.colab.output"]
    assert get_root_url(request, "/", root) == proxy.rstrip("/")


def test_remettre_a_blanc_efface_le_travail_mais_pas_le_drive(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    start_and_wait(studio)
    studio.g["run_export"](MP3, True, False, False)
    studio.g["run_save_drive"](MP3, True, False, "")
    work = studio.tmp / "content/deformer_studio"
    cached = Path(os.environ["GRADIO_TEMP_DIR"]) / "abc/a.wav"  # copie du fichier déposé, faite par Gradio
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"x")
    assert work in cached.parents and audio_files(work)

    studio.g["reset_workspace"]()

    assert audio_files(work) == []
    assert len(audio_files(studio.drive)) == 1
    assert studio.g["poll_job"]()[0] == ""  # l'ancien résultat ne revient pas
    with pytest.raises(Exception, match="séparation"):
        studio.g["run_export"](MP3, True, False, False)
    upload(studio, tone(studio.tmp / "b.wav"))
    assert "Terminé" in start_and_wait(studio)[0]


def test_remettre_a_blanc_est_refuse_pendant_un_calcul(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    studio.g["JOB"]["running"] = True
    with pytest.raises(Exception, match="Arrêtez d'abord le calcul"):
        studio.g["reset_workspace"]()
    assert studio.g["STUDIO_STATE"]["source_wav"].exists()


def test_remettre_a_blanc_rend_les_reglages_de_depart(studio):
    fields = studio.g["RESET_FIELDS"]
    upload(studio, tone(studio.tmp / "a.wav"))
    updates = studio.g["reset_page"]()
    page = {c._id: u for c, u in zip(studio.g["RESET_OUTPUTS"], updates, strict=True)}
    assert page[studio.g["file_summary"]._id] == studio.g["EMPTY_SUMMARY"]
    assert page[studio.g["orig_player"]._id]["visible"] is False
    assert page[studio.g["run_btn"]._id]["interactive"] is False
    assert "Prêt à traiter" not in page[studio.g["estimate_md"]._id]
    values = {c.label: u["value"] for c, u in zip(fields, updates, strict=False)}
    assert values["Objectif"] == ISOLATE
    assert values["Modèle"] == studio.g["modele_au_demarrage"]
    assert values["Début en secondes (0 = début du morceau)"] == 0
    settings = {c.label for c in studio.g["demo"].blocks.values() if getattr(c, "interactive", None) is not False
                and type(c).__name__ in {"File", "Radio", "CheckboxGroup", "Dropdown", "Number", "Slider", "Checkbox", "Textbox"}}
    assert settings - {c.label for c in fields} == {"Pistes à utiliser"}  # vidé avec les résultats


def test_relancer_ferme_l_ancien_lien_public(studio, monkeypatch):
    """Le tunnel survit à gr.close_all() : il exposerait l'atelier privé suivant, sans mot de passe."""
    from gradio import tunneling

    killed = []
    monkeypatch.setattr(tunneling, "CURRENT_TUNNELS", [types.SimpleNamespace(kill=lambda: killed.append(True))])
    studio.g["close_public_links"]()
    assert killed == [True] and tunneling.CURRENT_TUNNELS == []
    startup = cell_source().split("# --- Démarrage ---")[1]
    assert startup.index("close_public_links()") < startup.index("gr.close_all()") < startup.index(".launch(")


@pytest.mark.parametrize(
    ("gpu", "attendu"),
    [("NVIDIA L4", "calcul estimé sur GPU L4"), ("Tesla T4", "calcul estimé sur GPU T4"),
     ("NVIDIA A100-SXM4-40GB", "calcul estimé d'après un GPU L4")],
)
def test_l_estimation_nomme_la_carte_mesuree(studio, gpu, attendu):
    upload(studio, tone(studio.tmp / "a.wav"))
    studio.g.update(DEVICE="cuda", GPU_NAME=gpu)
    text = studio.g["build_estimate_markdown"]("Extraire les 12 instruments séparés", [], MODEL, 0.5, 0, 0)
    assert attendu in text


def test_l_estimation_est_plus_longue_sur_t4_que_sur_l4(studio):
    studio.g.update(DEVICE="cuda", GPU_NAME="NVIDIA L4")
    l4 = studio.g["estimate_seconds"](179.2, 12, "DeFormer-S", 0.5)
    studio.g["GPU_NAME"] = "Tesla T4"
    assert studio.g["estimate_seconds"](179.2, 12, "DeFormer-S", 0.5) > 2 * l4


def test_l_estimation_reflete_le_cout_commun_a_toutes_les_pistes(studio):
    """Mesuré sur L4 : l'étape commune domine, une seule piste coûte presque autant que douze."""
    estimate = studio.g["estimate_seconds"]
    one, twelve = (estimate(179.2, n, "DeFormer-M", 0.5) for n in (1, 12))
    assert one > 0.7 * twelve


# --- Moteur et dépendances ------------------------------------------------------------


@pytest.mark.parametrize("sr", [44100, 48000])
def test_mode_economie_identique_au_moteur_de_meta(studio, tiny_model, sr):
    from deformer import Separator

    torch.manual_seed(1)
    wav = torch.randn(2, int(5.3 * sr)) * 0.1
    sep = Separator(tiny_model, overlap=0.5, batch_size=2)
    names = ["ac_guitar", "vocals", "strings"]
    native = sep.separate(wav, sample_rate=sr, stems=names)
    economy = studio.g["separate_low_vram"](sep, wav, sr, names, "float32")
    for name in names:
        assert economy[name].shape == wav.shape
        assert torch.allclose(economy[name], native[name], atol=1e-5)


def test_dependance_deformer_et_poids_epingles():
    assert re.search(r'DEFORMER_COMMIT = "[0-9a-f]{40}"', cell_source()) and "DeFormer.git@{DEFORMER_COMMIT}" in cell_source()
    assert re.search(r'"gradio", "\d+\.\d+\.\d+"', cell_source())
    assert re.search(r'HF_REVISION = "[0-9a-f]{40}"', cell_source())


def test_parcours_complet_douze_pistes(studio):
    upload(studio, tone(studio.tmp / "Été B.mp3", channels=1))
    separate(studio, ALL_STEMS)
    files, _status = studio.g["run_export"](MP3, True, False, True)
    names = [Path(p).name for p in files["value"]]
    assert len(names) == 13 and names[0].endswith(".zip")
    assert all(n.startswith("Été B-") for n in names[1:])


# --- Points restés ouverts après les trois revues -------------------------------------


@pytest.mark.parametrize(("native", "expected"), [(True, "bfloat16"), (False, "float16")])
def test_la_precision_automatique_suit_la_carte(studio, monkeypatch, native, expected):
    """Le T4 ne calcule pas nativement en bfloat16."""
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: native or including_emulation)
    assert studio.g["auto_precision"]() == expected


def test_un_son_invalide_en_mode_auto_est_recalcule_en_float32(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    real, seen = studio.g["separate_low_vram"], []

    def flaky(sep, wav, sr, stems, precision, **kwargs):
        seen.append(precision)
        if precision != "float32":
            return {s: torch.full((2, 44100), float("inf")) for s in stems}
        return real(sep, wav, sr, stems, precision, **kwargs)

    studio.g["separate_low_vram"] = flaky
    studio.g["run_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "auto", 0, 0, KEEP_SR)
    assert len(seen) == 2 and seen[1] == "float32"
    assert studio.g["STUDIO_STATE"]["tracks"]


def real_ensure_model(studio):
    """La fonction du notebook, que la fixture remplace par un mini-modèle."""
    source = cell_source()
    start = source.index("def ensure_model(")
    scope = dict(studio.g)
    return load_source(source[start : source.index("\ndef format_duration(")], studio.tmp / "ensure_model.py", scope)


@pytest.mark.parametrize(
    "custom",
    ["http://169.254.169.254/x.pt", "https://exemple.org/m.pt", "https://huggingface.co.exemple.org/m.pt", "/etc/passwd", "/absent.pt"],
)
def test_modele_personnalise_refuse_hors_hugging_face_et_fichiers_pt(studio, custom):
    scope = real_ensure_model(studio)
    scope["load_model"] = lambda *_a, **_k: pytest.fail("chargé malgré tout")
    with pytest.raises(studio.g["gr"].Error, match="Modèle personnalisé"):
        scope["ensure_model"](MODEL, custom, True)


def test_modele_personnalise_valide_est_charge(studio, tiny_model, monkeypatch):
    path = studio.tmp / "mon.pt"
    path.write_bytes(b"x")
    scope, loaded = real_ensure_model(studio), []
    scope["load_model"] = lambda p, **_k: loaded.append(str(p)) or tiny_model
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda _url, dst, **_k: Path(dst).write_bytes(b"x"))
    for custom in (str(path), "https://huggingface.co/moi/m/resolve/main/m.pt?download=true"):
        assert scope["ensure_model"](MODEL, custom, True)[0] is tiny_model
    assert len(loaded) == 2


def test_lien_public_sans_drive_ni_modele_personnalise(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    studio.g["partager_par_lien_public"] = True
    with pytest.raises(studio.g["gr"].Error, match="lien public"):
        studio.g["run_save_drive"](MP3, True, False, "")
    assert audio_files(studio.drive) == []
    scope = real_ensure_model(studio)
    with pytest.raises(studio.g["gr"].Error, match="lien public"):
        scope["ensure_model"](MODEL, "https://huggingface.co/a/b.pt", True)


def test_deux_enregistrements_drive_ne_s_ecrasent_jamais(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    for fmt in (WAV, next(f for f in studio.g["EXPORT_FORMATS"] if "32-bit" in f), WAV):
        studio.g["run_save_drive"](fmt, True, False, "")
    kinds = sorted(sf.info(p).subtype for p in studio.drive.rglob("*.wav"))
    assert kinds == ["FLOAT", "PCM_24", "PCM_24"]


def test_sur_mesure_sans_instrument_n_annonce_pas_pret(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    text = studio.g["build_estimate_markdown"]("Choisir mes instruments sur mesure", [], MODEL, 0.5, 0, 0)
    assert "Prêt" not in text and "au moins un instrument" in text


def test_erreur_technique_du_modele_reste_hors_de_la_page(studio):
    upload(studio, tone(studio.tmp / "a.wav"))

    def broken(*_a):
        raise OSError("HTTPSConnectionPool token=abc")

    studio.g["ensure_model"] = broken
    text, _ = start_and_wait(studio)
    assert "abc" not in text and "modèle" in text


def test_nom_de_fichier_affiche_sans_mise_en_forme(studio):
    summary, *_ = upload(studio, tone(studio.tmp / "a_*b*_[c].wav"))
    assert r"a\_\*b\*\_\[c\].wav" in summary


def test_ni_telemetrie_ni_police_distante_ni_theme_sombre(studio):
    assert os.environ["GRADIO_ANALYTICS_ENABLED"] == "False"
    theme = studio.g["STUDIO_THEME"]
    assert "fonts.googleapis" not in " ".join(theme._stylesheets)
    assert theme.body_background_fill_dark == theme.body_background_fill
    assert theme.body_text_color_dark == theme.body_text_color


@pytest.mark.parametrize(
    ("seconds", "expected"), [(0.42, "0,4 s"), (30, "30 s"), (59.7, "1 min"), (179.2, "2 min 59 s"), (120, "2 min")]
)
def test_durees_lisibles(studio, seconds, expected):
    assert studio.g["format_duration"](seconds) == expected


# --- Constats de l'audit du 22 décembre 2026 --------------------------------------------


def restored(s):
    """Ce que reçoit une page rechargée, par nom de composant."""
    demo = s.g["demo"]
    load = [f for f in demo.fns.values() if any(t[1] == "load" for t in f.targets)]
    assert len(load) == 1, "aucun chargement de page prévu"
    return dict(zip([c._id for c in load[0].outputs], delivered(s, load[0], load[0].fn()), strict=True))


def delivered(s, wired, values):
    """Passe par Gradio, qui retire les valeurs des réponses qu'on lui rend."""
    return asyncio.run(s.g["demo"].postprocess_data(wired, list(values), None))


def by_name(s, name):
    return next(f for f in s.g["demo"].fns.values() if f.api_name == name)


def test_page_rechargee_retrouve_le_morceau_et_les_pistes(studio):
    delivered(studio, by_name(studio, "on_file_uploaded"), upload(studio, tone(studio.tmp / "a.wav")))
    start_and_wait(studio)
    delivered(studio, by_name(studio, "poll_job"), studio.g["poll_job"]())
    for _ in range(2):  # deux rechargements, ou deux invités
        page, g = restored(studio), studio.g
        assert page[g["results_group"]._id]["visible"] is True
        assert Path(page[g["track_audios"][0]._id]["value"]["path"]).exists()
        assert Path(page[g["orig_player"]._id]["value"]["path"]).exists()
        assert "a.wav" in page[g["file_summary"]._id]
        assert page[g["run_btn"]._id]["interactive"] is True
        assert page[g["run_btn"]._id]["value"] == "Séparer mon morceau"


def test_page_rechargee_pendant_un_calcul_reprend_le_suivi(studio):
    studio.g["JOB"].update(text="Fenêtre 3/9", running=True)
    page = restored(studio)
    assert page[studio.g["run_status"]._id] == "Fenêtre 3/9"
    assert page[studio.g["progress_timer"]._id]["active"] is True


def test_page_rechargee_garde_les_pistes_apres_un_calcul_echoue(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    start_and_wait(studio)

    def broken(*_a):
        raise OSError

    studio.g["ensure_model"] = broken
    start_and_wait(studio)
    assert restored(studio)[studio.g["results_group"]._id]["visible"] is True


def test_un_nouveau_depot_ne_laisse_pas_reapparaitre_les_anciennes_pistes(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    start_and_wait(studio)
    upload(studio, tone(studio.tmp / "b.wav"))
    group = studio.g["results_group"]._id
    assert "visible" not in restored(studio)[group] or not restored(studio)[group]["visible"]
    assert "visible" not in studio.g["poll_job"]()[3]


def test_arret_demande_des_le_lancement_est_respecte(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    g = studio.g
    g["start_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "float32", 0, 0, KEEP_SR)
    g["request_stop"]()
    deadline = time.time() + 20
    while g["JOB"]["running"] and time.time() < deadline:
        time.sleep(0.05)
    assert "arrêté" in g["JOB"]["text"] and not g["STUDIO_STATE"]["tracks"]


def test_relancer_la_cellule_arrete_le_calcul_et_coupe_le_lien_public(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    g, order = studio.g, []
    entered = threading.Event()

    def endless(*_a, progress_cb, **_k):
        entered.set()
        for _ in range(400):
            time.sleep(0.05)
            progress_cb(0.1)

    g["separate_low_vram"] = endless
    g["start_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "float32", 0, 0, KEEP_SR)
    assert entered.wait(10)
    g["close_public_links"] = lambda: order.append("coupé")
    head = cell_source().split("import contextlib")[0]
    exec_scope = {k: v for k, v in g.items() if not k.startswith("__")}
    load_source(head, studio.tmp / "relance.py", exec_scope)
    assert order == ["coupé"]
    assert not g["JOB"]["running"] and "arrêté" in g["JOB"]["text"]


def test_un_depot_lent_ne_remplace_pas_le_dernier(studio):
    big, small = tone(studio.tmp / "gros.wav"), tone(studio.tmp / "petit.wav")
    real_run = subprocess.run

    def slow(cmd, *args, **kwargs):
        if cmd[0] == "ffmpeg" and big in cmd:
            studio.g["subprocess"].run = real_run
            upload(studio, small)
        return real_run(cmd, *args, **kwargs)

    studio.g["subprocess"] = types.SimpleNamespace(
        run=slow, CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired
    )
    late = upload(studio, big)
    assert studio.g["STUDIO_STATE"]["source_label"] == "petit"
    assert not isinstance(late[0], str)


def test_une_liste_de_lecture_ne_lit_pas_un_autre_fichier(studio):
    secret = tone(studio.drive / "prive.mp3", seconds=3)
    playlist = studio.tmp / "piege.m3u8"
    playlist.write_text(f"#EXTM3U\n#EXT-X-TARGETDURATION:3\n#EXTINF:3,\n{secret}\n#EXT-X-ENDLIST\n")
    for name in ("piege.m3u8", "piege.mp3"):
        summary = upload(studio, str(playlist.rename(studio.tmp / name)))[0]
        playlist = studio.tmp / name
        assert "Fichier prêt" not in summary
    assert studio.g["STUDIO_STATE"]["source_wav"] is None


@pytest.mark.parametrize("ext", ["mp3", "wav", "flac", "m4a", "ogg", "opus", "aiff", "mp4", "mov", "mkv", "webm", "wma", "aac", "avi"])
def test_formats_annonces_acceptes(studio, ext):
    codec = ["-c:a", "libopus"] if ext == "webm" else []
    path = studio.tmp / f"son.{ext}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=1:sample_rate=48000", "-ac", "2", *codec, str(path)],
        check=True,
    )
    assert "Fichier prêt" in upload(studio, str(path))[0]


def test_modele_abime_est_telecharge_de_nouveau(studio, tiny_model):
    scope, calls = real_ensure_model(studio), []
    good, bad = studio.tmp / "bon.pt", studio.tmp / "abime.pt"

    def download(_repo, name, revision, force_download=False):
        calls.append(force_download)
        return str(good if force_download else bad)

    def verify(path, _name):
        if path == bad:
            raise studio.g["gr"].Error("corrompu")
        return "vérifiée"

    scope.update(hf_hub_download=download, verify_sha256=verify, load_model=lambda p, **_k: tiny_model if p == str(good) else None)
    assert scope["ensure_model"](MODEL, "", True)[0] is tiny_model
    assert calls == [False, True]


def test_deux_modeles_de_meme_nom_ne_sont_pas_confondus(studio, tiny_model, monkeypatch):
    scope, loaded = real_ensure_model(studio), []
    monkeypatch.setattr(torch.hub, "download_url_to_file", lambda url, dst, **_k: Path(dst).write_text(url))
    scope["load_model"] = lambda p, **_k: loaded.append(Path(p).read_text()) or tiny_model
    urls = [f"https://huggingface.co/{who}/m/resolve/main/model.pt" for who in ("alice", "bob")]
    for url in urls:
        scope["ensure_model"](MODEL, url, True)
    assert loaded == urls


def test_ecoute_impossible_garde_les_pistes_affichees(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    played = next((studio.tmp / "content/deformer_studio").glob("ecoute_*/*.mp3"))

    def full(*_a, **_k):
        raise OSError("disque plein")

    studio.g["save_tracks"] = full
    with pytest.raises(OSError, match="disque"):
        separate(studio, "Isoler la voix")
    assert list(studio.g["STUDIO_STATE"]["tracks"]) == ["ac_guitar"] and played.exists()


@pytest.mark.parametrize(("public", "link"), [(True, True), (True, False), (False, False)])
def test_demarrage_mot_de_passe_en_public_seulement(studio, monkeypatch, capsys, public, link):
    launched = {}
    real = inspect.signature(studio.g["gr"].Blocks.launch)

    def launch(_self, **kwargs):
        real.bind(_self, **kwargs)  # refuse un paramètre inconnu de Gradio
        launched.update(kwargs)
        return None, "http://127.0.0.1:7860", "https://lien.exemple" if link else None

    monkeypatch.setattr(studio.g["gr"].Blocks, "launch", launch)
    output = types.ModuleType("google.colab.output")
    output.eval_js = lambda *_a, **_k: "https://proxy.exemple/"
    monkeypatch.setitem(sys.modules, "google.colab.output", output)
    page = types.ModuleType("IPython.display")
    page.HTML, page.display = str, lambda _html: None
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display", page)
    source = cell_source().replace("autoriser_cpu = False", "autoriser_cpu = True")
    source = source.replace("/content/", f"{studio.tmp}/content/")
    source = source.replace("partager_par_lien_public = False", f"partager_par_lien_public = {public}")
    source = source.replace('ensure_model(modele_au_demarrage, "", True)', "pass")
    load_source(source, studio.tmp / "demarrage.py")
    assert launched["share"] is public
    assert launched["run_history"] is False and launched["max_file_size"]
    assert launched["allowed_paths"] == [f"{studio.tmp}/content/deformer_studio"]
    assert launched["root_path"] == (None if public else "https://proxy.exemple")
    if public:
        user, password = launched["auth"]
        assert user == "studio" and len(password) >= 12
        text = capsys.readouterr().out
        assert (password in text and "https://lien.exemple" in text) is link
        assert ("n'a pas pu être créé" in text) is not link
    else:
        assert "auth" not in launched


def test_nom_tres_long_et_son_vide(studio):
    summary = upload(studio, tone(studio.tmp / f"{'é' * 110}.wav"))[0]
    assert "Fichier prêt" in summary
    separate(studio)
    assert "Mix prêt" in studio.g["run_custom_mix"]("Additionner les pistes sélectionnées", ["Guitare acoustique / Ukulélé"], "b" * 300)[0]
    empty = studio.tmp / "vide.wav"
    sf.write(empty, torch.zeros(0, 2).numpy(), 44100)
    assert "Fichier prêt" not in upload(studio, str(empty))[0]


def test_mp3_a_320_kbps_meme_pour_une_source_basse_frequence(studio):
    upload(studio, tone(studio.tmp / "memo.wav", sr=16000, seconds=2))
    separate(studio)
    files, _ = studio.g["run_export"](MP3, True, False, False)
    rate = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=bit_rate", "-of", "csv=p=0", files["value"][0]],
        capture_output=True, text=True, check=True,
    ).stdout
    assert int(rate) == 320000


def test_empreinte_differente_refusee(studio):
    model, sums = studio.tmp / "m.pt", studio.tmp / "checksums.sha256"
    model.write_bytes(b"poids")
    studio.g["hf_hub_download"] = lambda *_a, **_k: str(sums)
    sums.write_text(f"{hashlib.sha256(b'poids').hexdigest()}  m.pt")
    assert "vérifiée" in studio.g["verify_sha256"](model, "m.pt")
    model.write_bytes(b"autre")
    with pytest.raises(studio.g["gr"].Error, match="corrompu"):
        studio.g["verify_sha256"](model, "m.pt")


def test_cases_d_export_changent_les_fichiers(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    loud, silent = torch.full((2, 44100), 2.0), torch.zeros(2, 44100)
    studio.g["separate_low_vram"] = lambda *_a, **_k: {"vocals": loud, "bass": silent}
    studio.g["run_separation"]("Choisir mes instruments sur mesure", ["Voix", "Basse"], MODEL, "", True, 0.5, 1, True, "float32", 0, 0, KEEP_SR)
    raw = next(f for f in studio.g["EXPORT_FORMATS"] if "32-bit" in f)

    def export(clip, active):
        files = studio.g["run_export"](raw, clip, active, False)[0]["value"]
        return [sf.read(f)[0].max() for f in files]

    assert export(True, True) == pytest.approx([0.99])
    assert export(False, True) == pytest.approx([2.0])
    assert len(export(True, False)) == 2


def test_frequence_demandee_est_appliquee(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=3))
    separate(studio, start=1, end=2, sr_mode="48000 Hz")
    name = studio.g["run_export"](WAV, True, False, False)[0]["value"][0]
    assert sf.info(name).samplerate == 48000 and sf.info(name).frames == 48000
    assert len(list(studio.g["STUDIO_STATE"]["source_wav"].parent.glob("*.wav"))) == 1  # pas de copie oubliée


def test_deux_lancements_simultanes_un_seul_calcul(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    g, gate, answers = studio.g, threading.Barrier(2), []

    class SlowJob(dict):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            if key == "running" and not value:
                time.sleep(0.1)  # laisse à l'autre clic le temps de lire la même réponse
            return value

    g["JOB"] = SlowJob(g["JOB"])
    g["run_separation"] = lambda *_a: None

    def click():
        gate.wait()
        try:
            g["start_separation"]()
            answers.append("lancé")
        except g["gr"].Error:
            answers.append("refusé")

    clicks = [threading.Thread(target=click) for _ in range(2)]
    for c in clicks:
        c.start()
    for c in clicks:
        c.join()
    assert sorted(answers) == ["lancé", "refusé"]


def test_un_depot_efface_les_messages_du_morceau_precedent(studio):
    g = studio.g
    expected = [g["reset_status"]._id, g["run_status"]._id]
    wired = [f for f in g["demo"].fns.values() if (g["upload_file"]._id, "upload") in f.targets]
    clear = next(f for f in wired if [c._id for c in f.outputs] == expected)
    g["JOB"].update(text="Terminé", running=False)
    assert clear.fn() == ("", "")
    g["JOB"].update(text="Fenêtre 3/9", running=True)
    assert clear.fn() == ("", "Fenêtre 3/9")  # un calcul en cours reste suivi


def test_l_en_tete_n_annonce_pas_de_gpu_sur_processeur(studio):
    page = str(studio.g["demo"].config["components"])
    assert "Accélération GPU" not in page and "CPU (mode lent)" in page


def test_arret_et_progression_sans_le_mode_economie(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=40))
    g, seen = studio.g, []
    g["start_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, False, "auto", 0, 0, KEEP_SR)
    deadline = time.time() + 30
    while g["JOB"]["running"] and time.time() < deadline:
        seen.append(g["JOB"]["text"])
        if "Fenêtre" in seen[-1]:
            g["request_stop"]()
        time.sleep(0.01)
    assert any("Fenêtre" in t for t in seen)
    assert "arrêté" in g["JOB"]["text"] and not g["STUDIO_STATE"]["tracks"]


def test_morceau_trop_long_pour_la_memoire_propose_un_extrait(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=20))
    studio.g["free_memory"] = lambda: 30_000_000
    studio.g["ensure_model"] = lambda *_a: pytest.fail("modèle préparé pour rien")
    with pytest.raises(studio.g["gr"].Error, match="Début et Fin"):
        separate(studio, ALL_STEMS)


def test_un_extrait_court_d_un_morceau_long_reste_possible(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=60))
    studio.g["free_memory"] = lambda: 30_000_000
    separate(studio, start=10, end=12)
    assert studio.g["STUDIO_STATE"]["orig_tensor"].untyped_storage().nbytes() == 2 * 44100 * 2 * 4


def test_fichier_de_plus_de_trois_heures_refuse(studio):
    studio.g["MAX_SOURCE_SECONDS"] = 2
    assert "trop long" in upload(studio, tone(studio.tmp / "a.wav", seconds=5))[0]
    assert studio.g["STUDIO_STATE"]["source_wav"] is None
    assert "Fichier prêt" in upload(studio, tone(studio.tmp / "b.wav", seconds=1))[0]


def test_un_nouveau_depot_efface_les_anciens_fichiers(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    studio.g["run_export"](MP3, True, False, False)
    work = studio.tmp / "content/deformer_studio"
    recent = work / "cache/depot-recent/c.wav"
    recent.parent.mkdir(parents=True)
    recent.write_bytes(b"x")
    old = [d for d in (*(work / "uploads").iterdir(), *(work / "exports").iterdir())]
    assert len(old) == 2
    for d in old:
        for item in (*d.iterdir(), d):
            os.utime(item, (time.time() - 3600,) * 2)
    os.utime(recent.parent, (time.time() - 3600,) * 2)  # Gradio ressert un fichier sans toucher à son dossier
    upload(studio, tone(studio.tmp / "b.wav"))
    assert not any(d.exists() for d in old) and recent.exists()
    assert studio.g["STUDIO_STATE"]["source_wav"].exists()


def test_un_depot_pendant_un_calcul_n_efface_rien(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    used = studio.g["STUDIO_STATE"]["source_wav"]
    os.utime(used.parent, (time.time() - 3600,) * 2)
    studio.g["JOB"]["running"] = True
    upload(studio, tone(studio.tmp / "b.wav"))
    assert used.exists()


def test_remise_a_blanc_refusee_pendant_un_export(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    real, seen = studio.g["save_tracks"], []

    def during(*args, **kwargs):
        with pytest.raises(studio.g["gr"].Error, match="en cours"):
            studio.g["reset_workspace"]()
        seen.append(True)
        return real(*args, **kwargs)

    studio.g["save_tracks"] = during
    files, _ = studio.g["run_export"](MP3, True, False, False)
    assert seen and Path(files["value"][0]).exists()
    studio.g["reset_workspace"]()  # permise dès que l'export est fini
    assert studio.g["STUDIO_STATE"]["source_wav"] is None


def test_deux_mix_de_meme_nom_gardent_chacun_leur_fichier(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    mix = [studio.g["run_custom_mix"]("Additionner les pistes sélectionnées", ["Guitare acoustique / Ukulélé"], "x")[1]["value"] for _ in range(2)]
    assert mix[0] != mix[1] and all(Path(m).exists() for m in mix)


def test_enregistrement_drive_interrompu_ne_laisse_rien(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)

    def quota(out_dir, *_a, **_k):
        (out_dir / "debut.mp3").write_bytes(b"x")
        raise OSError("quota")

    real, studio.g["save_tracks"] = studio.g["save_tracks"], quota
    with pytest.raises(OSError, match="quota"):
        studio.g["run_save_drive"](MP3, True, False, "Pistes")
    assert list((studio.drive / "Pistes").iterdir()) == []
    studio.g["save_tracks"] = real
    assert "Copié" in studio.g["run_save_drive"](MP3, True, False, "Pistes")
    assert len(audio_files(studio.drive)) == 1


def test_modele_remplace_au_meme_chemin_est_recharge(studio, tiny_model):
    path, loaded = studio.tmp / "mon.pt", []
    scope = real_ensure_model(studio)
    scope["load_model"] = lambda p, **_k: loaded.append(Path(p).read_bytes()) or tiny_model
    for content in (b"un", b"un", b"deux"):
        if not path.exists() or path.read_bytes() != content:
            path.write_bytes(content)
        scope["ensure_model"](MODEL, str(path), True)
    assert loaded == [b"un", b"deux"]


def test_modele_sans_la_piste_demandee_le_dit(studio, tiny_model):
    upload(studio, tone(studio.tmp / "a.wav"))
    poor = types.SimpleNamespace(cfg=types.SimpleNamespace(sources=["vocals"]))
    studio.g["ensure_model"] = lambda *_a: (poor, "x", "")
    with pytest.raises(studio.g["gr"].Error, match="ne sait pas extraire.*Guitare acoustique"):
        separate(studio)


def test_extrait_trop_court_dit_la_vraie_cause(studio):
    with pytest.raises(ValueError, match="trop court"):
        studio.g["resolve_extract"](180, 10, 10.05)
    with pytest.raises(ValueError, match="ne dure que"):
        studio.g["resolve_extract"](180, 200, 0)


def test_erreur_au_depot_expliquee_dans_la_page(studio):
    studio.g["probe_audio"] = lambda _p: 1 / 0
    wired = by_name(studio, "on_file_uploaded")
    result = wired.fn("x.wav", ISOLATE, [], MODEL, 0.5, 0, 0)
    assert len(result) == len(wired.outputs) and "erreur inattendue" in result[0]


@pytest.mark.parametrize("tool", ["ffprobe", "ffmpeg"])
def test_fichier_qui_bloque_la_lecture_est_abandonne(studio, tool):
    real = subprocess.run

    def stuck(cmd, *args, timeout=None, **kwargs):
        if cmd[0] != tool:
            return real(cmd, *args, timeout=timeout, **kwargs)
        assert timeout, f"{cmd[0]} sans délai maximal"
        raise subprocess.TimeoutExpired(cmd, timeout)

    path = tone(studio.tmp / "a.wav")
    studio.g["subprocess"] = types.SimpleNamespace(
        run=stuck, CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired
    )
    assert "Fichier prêt" not in upload(studio, path)[0]


def test_aucun_texte_lu_comme_une_formule(studio):
    texts = [c for c in studio.g["demo"].blocks.values() if type(c).__name__ == "Markdown"]
    assert texts and all(c.latex_delimiters == [] for c in texts)


def test_autorisation_drive_refusee_n_empeche_pas_l_atelier(studio, capsys):
    def refused(*_a, **_k):
        raise RuntimeError("credential propagation was unsuccessful")

    studio.drive.rmdir()
    sys.modules["google.colab"].drive.mount = refused
    studio.g["mount_drive"]()
    text = capsys.readouterr().out
    assert "Google Drive n'est pas connecté" in text and "relancez la cellule" in text
    assert "credential propagation was unsuccessful" in text  # la vraie cause reste lisible


# --- Second audit ShipGuard ---------------------------------------------------------


def test_relancer_libere_les_anciennes_pistes_si_la_memoire_manque(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=20))
    separate(studio)
    g = studio.g
    # Assez pour ce calcul une fois les anciennes pistes libérées, pas avant.
    g["free_memory"] = lambda: 25_000_000 if g["STUDIO_STATE"]["tracks"] else 40_000_000
    separate(studio)
    assert list(g["STUDIO_STATE"]["tracks"]) == ["ac_guitar"]


def test_calcul_impossible_ne_sacrifie_pas_les_pistes(studio):
    upload(studio, tone(studio.tmp / "a.wav", seconds=20))
    separate(studio)
    studio.g["free_memory"] = lambda: 1_000_000
    with pytest.raises(studio.g["gr"].Error, match="Début et Fin"):
        separate(studio, ALL_STEMS)
    assert list(studio.g["STUDIO_STATE"]["tracks"]) == ["ac_guitar"]


@pytest.mark.parametrize(("step", "kept"), [("ensure_model", True), ("separate_low_vram", False)])
def test_les_pistes_ne_sont_liberees_qu_au_dernier_moment(studio, step, kept):
    g = studio.g
    upload(studio, tone(studio.tmp / "a.wav", seconds=20))
    start_and_wait(studio)
    g["free_memory"] = lambda: 25_000_000 if g["STUDIO_STATE"]["tracks"] else 40_000_000
    g[step] = lambda *_a, **_k: 1 / 0
    with pytest.raises((g["gr"].Error, ZeroDivisionError)):
        separate(studio)
    assert bool(g["STUDIO_STATE"]["tracks"]) is kept
    assert g["poll_job"]()[3].get("visible") is (None if kept else False)  # la page ne propose pas de pistes perdues


def test_dossier_de_depot_impossible_ne_bloque_pas_l_atelier(studio, monkeypatch):
    upload(studio, tone(studio.tmp / "a.wav"))
    with monkeypatch.context() as m:
        m.setattr(studio.g["tempfile"], "mkdtemp", lambda *_a, **_k: (_ for _ in ()).throw(OSError("disque plein")))
        with pytest.raises(OSError, match="disque"):
            upload(studio, tone(studio.tmp / "b.wav"))
    assert studio.g["STUDIO_STATE"]["upload"] is None
    separate(studio)


def test_debut_minuscule_avec_changement_de_frequence(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio, start=1e-5, sr_mode="48000 Hz")
    assert studio.g["STUDIO_STATE"]["tracks_sr"] == 48000


@pytest.mark.parametrize("low_vram", [True, False])
def test_arret_pendant_la_derniere_fenetre_est_respecte(studio, low_vram):
    upload(studio, tone(studio.tmp / "a.wav"))
    name = "separate_low_vram" if low_vram else "separate_native"
    real = studio.g[name]
    studio.g[name] = lambda *a, **k: [real(*a, **k), studio.g["request_stop"]()][0]
    with pytest.raises(studio.g["gr"].Error, match="arrêté"):
        separate(studio, low_vram=low_vram)


def test_fichier_disparu_pendant_le_nettoyage(studio):
    broken = Path(os.environ["GRADIO_TEMP_DIR"]) / "abc/disparu.wav"
    broken.parent.mkdir(parents=True)
    broken.symlink_to(studio.tmp / "absent.wav")
    assert "Fichier prêt" in upload(studio, tone(studio.tmp / "a.wav"))[0]


def test_depot_a_la_fin_du_calcul_ne_laisse_pas_de_pistes_fantomes(studio):
    """Un dépôt arrive à chaque écriture de l'état : pistes affichées et pistes exportables vont ensemble."""
    g, other = studio.g, tone(studio.tmp / "b.wav")
    upload(studio, tone(studio.tmp / "a.wav"))
    threads = []

    class State(dict):
        def update(self, *args, **kwargs):
            super().update(*args, **kwargs)
            if kwargs.get("tracks") and not threads:
                threads.append(threading.Thread(target=upload, args=(studio, other)))
                threads[0].start()
                time.sleep(0.3)

    g["STUDIO_STATE"] = State(g["STUDIO_STATE"])
    separate(studio)
    threads[0].join()
    assert not g["STUDIO_STATE"]["tracks"] and not g["STUDIO_STATE"]["tracks_view"] and not g["JOB"]["result"]


@pytest.mark.parametrize("answer", [None, TimeoutError("délai")])
def test_colab_muet_explique_quoi_faire(studio, monkeypatch, answer):
    def eval_js(*_a, **_k):
        if answer:
            raise answer

    output = types.ModuleType("google.colab.output")
    output.eval_js = eval_js
    monkeypatch.setitem(sys.modules, "google.colab.output", output)
    with pytest.raises(RuntimeError, match="relancez la cellule"):
        studio.g["colab_root_path"](7860)


def test_l_original_s_ecoute_en_mp3(studio):
    player = upload(studio, tone(studio.tmp / "a.wav", seconds=3))[1]
    assert player["value"].endswith(".mp3") and sf.info(player["value"]).duration == pytest.approx(3, abs=0.1)


def test_arret_demande_reste_affiche_puis_devient_inutile(studio):
    g = studio.g
    g["JOB"].update(running=True, text="Préparation du modèle")
    assert "Arrêt demandé" in g["request_stop"]() and "Arrêt demandé" in g["poll_job"]()[0]
    g["STOP_REQUESTED"].clear()
    g["JOB"].update(computed=True, text="Préparation des lecteurs")
    assert "déjà terminé" in g["request_stop"]() and "lecteurs" in g["poll_job"]()[0]


def test_un_arret_trop_tardif_ne_perd_pas_les_pistes(studio):
    g, answers, real = studio.g, [], studio.g["save_tracks"]
    upload(studio, tone(studio.tmp / "a.wav"))
    g["save_tracks"] = lambda *a, **k: answers.append(g["request_stop"]()) or real(*a, **k)
    assert "Terminé" in start_and_wait(studio)[0]
    assert "déjà terminé" in answers[0] and g["STUDIO_STATE"]["tracks"]


def test_effacer_le_fichier_efface_aussi_le_message(studio):
    g = studio.g
    events = {event for f in g["demo"].fns.values() if g["run_status"] in f.outputs for ident, event in f.targets if ident == g["upload_file"]._id}
    assert events == {"upload", "clear"}


def test_remise_a_blanc_pendant_un_depot(studio):
    g, real = studio.g, studio.g["probe_audio"]

    def probe(path):
        g["reset_workspace"]()
        return real(path)

    g["probe_audio"] = probe
    result = upload(studio, tone(studio.tmp / "a.wav"))
    assert "Fichier prêt" not in str(result[0]) and g["STUDIO_STATE"]["source_wav"] is None


def test_fil_de_calcul_impossible_a_lancer(studio, monkeypatch):
    def refuse(_self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    with pytest.raises(studio.g["gr"].Error, match="relancez la cellule"):
        studio.g["start_separation"]()
    assert not studio.g["JOB"]["running"]


def test_relance_ferme_l_ancien_atelier_puis_attend_ses_exports(studio, monkeypatch):
    header = cell_source().split("import contextlib")[0]
    steps = []
    lock = types.SimpleNamespace(acquire=lambda timeout: steps.append("export") or True, release=lambda: steps.append("libre"))
    old = {"gr": types.SimpleNamespace(close_all=lambda: steps.append("fermé")), "close_public_links": lambda: steps.append("lien"),
           "JOB": {"running": False}, "FILES_LOCK": lock}
    load_source(header, studio.tmp / "entete.py", old)
    assert steps == ["lien", "fermé", "export", "libre"]


def test_modele_deja_verifie_n_est_pas_recharge(studio, tiny_model):
    scope, loaded = real_ensure_model(studio), []
    scope.update(hf_hub_download=lambda *_a, **_k: "m.pt", verify_sha256=lambda *_a: "vérifiée",
                 load_model=lambda *_a, **_k: loaded.append(1) or tiny_model)
    for check in (False, True, False, True):
        scope["ensure_model"](MODEL, "", check)
    assert len(loaded) == 2  # le premier n'avait pas été vérifié


@pytest.mark.parametrize(("low_vram", "advice"), [(True, "float32"), (False, "économie de mémoire")])
def test_son_invalide_donne_un_conseil_utile(studio, low_vram, advice):
    upload(studio, tone(studio.tmp / "a.wav"))
    bad = {"ac_guitar": torch.full((2, 44100), float("nan"))}
    studio.g["separate_low_vram"] = studio.g["separate_native"] = lambda *_a, **_k: bad
    with pytest.raises(studio.g["gr"].Error, match=advice):
        separate(studio, low_vram=low_vram)


@pytest.mark.parametrize(("stderr", "expected"), [("No space left on device", "disque"), ("Invalid data", "abîmé")])
def test_echec_de_conversion_dit_la_cause_et_ne_laisse_rien(studio, capsys, stderr, expected):
    path, real = tone(studio.tmp / "a.wav"), subprocess.run

    def broken(cmd, *args, **kwargs):
        if cmd[0] == "ffmpeg":
            raise subprocess.CalledProcessError(1, cmd, stderr=stderr)
        return real(cmd, *args, **kwargs)

    studio.g["subprocess"] = types.SimpleNamespace(
        run=broken, CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired
    )
    assert expected in upload(studio, path)[0]
    assert stderr in capsys.readouterr().out
    assert list((studio.tmp / "content/deformer_studio/uploads").iterdir()) == []


def test_un_ancien_depot_illisible_ne_remplace_pas_le_nouveau(studio):
    g, real = studio.g, studio.g["probe_audio"]
    good = tone(studio.tmp / "b.wav")

    def slow(path):
        if path.name != "a.txt":
            return real(path)
        upload(studio, good)
        return False, 0, 0.0

    g["probe_audio"] = slow
    assert "Aucune piste" not in str(upload(studio, str(studio.tmp / "a.txt"))[0])
    assert g["STUDIO_STATE"]["source_label"] == "b"


def test_calcul_demande_pendant_la_conversion_dit_d_attendre(studio):
    g, seen, real = studio.g, [], studio.g["probe_audio"]

    def probe(path):
        with pytest.raises(g["gr"].Error, match="en préparation"):
            separate(studio)
        seen.append(g["restore_page"]())
        return real(path)

    g["probe_audio"] = probe
    upload(studio, tone(studio.tmp / "a.wav"))
    assert "en cours de préparation" in str(seen[0])
    separate(studio)  # possible dès que le fichier est prêt


def test_debut_ou_fin_negatif_refuse_en_francais(studio):
    for start, end in ((-5, 0), (0, -5)):
        with pytest.raises(ValueError, match="négatif"):
            studio.g["resolve_extract"](180, start, end)
    assert all(studio.g[n].minimum is None for n in ("start_num", "end_num"))


def test_mix_refuse_une_piste_disparue(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    with pytest.raises(studio.g["gr"].Error, match="Rechargez la page"):
        studio.g["run_custom_mix"]("Additionner les pistes sélectionnées", ["Guitare acoustique / Ukulélé", "Voix"], "x")


def test_raccourci_de_dossier_drive_accepte(studio):
    target = studio.drive.parent / ".shortcut-targets-by-id/123/Musique"
    target.mkdir(parents=True)
    (studio.drive / "Musique").symlink_to(target)
    (studio.drive / "Dehors").symlink_to(studio.tmp)
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    assert "Musique" in studio.g["run_save_drive"](MP3, True, False, "Musique")
    assert len(audio_files(target)) == 1
    with pytest.raises(studio.g["gr"].Error, match="dossier"):
        studio.g["run_save_drive"](MP3, True, False, "Dehors")


def test_lecteurs_sans_bouton_partager(studio):
    players = [c for c in studio.g["demo"].blocks.values() if type(c).__name__ == "Audio"]
    assert len(players) > 13 and all(c.buttons == ["download"] for c in players)


def test_page_rechargee_retrouve_export_et_mix(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    files = studio.g["run_export"](MP3, True, False, False)[0]["value"]
    mix = studio.g["run_custom_mix"]("Additionner les pistes sélectionnées", ["Guitare acoustique / Ukulélé"], "x")[2]["value"]
    page = str(studio.g["restore_page"]())
    assert files[0] in page and mix in page and "Export prêt" in page and "Mix prêt" in page


def test_autre_version_de_deformer_refusee(studio, monkeypatch):
    g = studio.g
    for commit, ok in ((g["DEFORMER_COMMIT"], True), ("0" * 40, False)):
        dist = types.SimpleNamespace(read_text=lambda _n, c=commit: json.dumps({"vcs_info": {"commit_id": c}}))
        monkeypatch.setattr(importlib.metadata, "distribution", lambda _n, d=dist: d)
        assert g["other_deformer"]() is not ok


def test_le_clavier_suit_la_remise_a_blanc(studio):
    scripts = [f.js for f in studio.g["demo"].fns.values() if f.js]
    ids = {c.elem_id for c in studio.g["demo"].blocks.values() if getattr(c, "elem_id", None)}
    wanted = set(re.findall(r'getElementById\("([^"]+)"\)', " ".join(map(str, scripts))))
    assert wanted == {"remise-a-blanc", "remise-oui"} and wanted <= ids


# --- Correctifs complémentaires (bornes d'extrait, dépôt en cours de calcul, garde-fous) ---


def test_bornes_d_extrait_coherentes_dans_la_reponse_unique_du_depot(studio):
    g = studio.g
    # Aucun second événement upload/clear ne doit modifier Début/Fin en parallèle de on_file_uploaded (I1).
    bounds_ids = {g["start_num"]._id, g["end_num"]._id}
    parallel = [
        f for f in g["demo"].fns.values()
        if any(ident == g["upload_file"]._id and ev in {"upload", "clear"} for ident, ev in f.targets)
        and bounds_ids & {c._id for c in f.outputs}
    ]
    assert parallel == []

    # Scénario A : Fin = 30 saisi avant dépôt d'un morceau de 60 s -> l'extrait valide est conservé tel quel.
    kept = upload(studio, tone(studio.tmp / "long.wav", seconds=60), start=0, end=30)
    assert "extrait 0 s → 30 s" in kept[2] and kept[3]["interactive"] is True
    assert kept[5] == g["gr"].skip() and kept[6] == g["gr"].skip()

    # Scénario B : Début = 60, Fin = 90 hérités d'un ancien morceau -> sur un morceau de 2 s,
    # la même réponse remet Début/Fin à (0, 0), affiche « Prêt à traiter » et garde le bouton actif (ainsi qu'au rechargement).
    reset_short = upload(studio, tone(studio.tmp / "court.wav", seconds=2), start=60, end=90)
    assert "Prêt à traiter" in reset_short[2] and reset_short[3]["interactive"] is True
    assert (reset_short[5], reset_short[6]) == (0, 0)
    delivered(studio, by_name(studio, "on_file_uploaded"), reset_short)
    page = restored(studio)
    assert page[g["run_btn"]._id]["interactive"] is True and "Prêt à traiter" in page[g["estimate_md"]._id]

    # Retirer le fichier remet aussi Début et Fin à (0, 0) dans la même réponse.
    cleared = upload(studio, None, start=10, end=20)
    assert cleared[3]["interactive"] is False and (cleared[5], cleared[6]) == (0, 0)

    # Après chargement valide, vider la sélection sur mesure ou saisir des bornes inversées désactive le bouton,
    # puis revenir à un réglage valide le réactive.
    upload(studio, tone(studio.tmp / "court.wav", seconds=2))
    _, _, btn = g["on_preset_change"]("Choisir mes instruments sur mesure", [], MODEL, 0.5, 0, 0)
    assert btn["interactive"] is False
    _, btn_bad_end = g["update_estimate"](ISOLATE, [], MODEL, 0.5, 2, 1)
    assert btn_bad_end["interactive"] is False
    _, btn_ok = g["update_estimate"](ISOLATE, [], MODEL, 0.5, 0, 1)
    assert btn_ok["interactive"] is True


def test_depot_ou_retrait_pendant_un_calcul_adapte_le_message_et_garde_les_pistes(studio):
    upload(studio, tone(studio.tmp / "premier.wav"))
    real = studio.g["separate_low_vram"]

    def swap(*args, **kwargs):
        upload(studio, tone(studio.tmp / "second.wav"))
        return real(*args, **kwargs)

    studio.g["separate_low_vram"] = swap
    separate(studio)
    text = studio.g["JOB"]["text"]
    assert "Terminé" in text and "premier" in text and "nouveau fichier" in text

    # Si le fichier a seulement été retiré pendant le calcul, ne pas parler de « nouveau fichier déposé ».
    upload(studio, tone(studio.tmp / "troisieme.wav"))
    studio.g["separate_low_vram"] = lambda *a, **k: [upload(studio, None), real(*a, **k)][1]
    separate(studio)
    text_cleared = studio.g["JOB"]["text"]
    assert "Terminé" in text_cleared and "troisieme" in text_cleared and "nouveau fichier" not in text_cleared


def test_copie_drive_retrouvee_au_rechargement_et_export_avec_delai_maximal(studio):
    upload(studio, tone(studio.tmp / "a.wav"))
    separate(studio)
    msg = studio.g["run_save_drive"](MP3, True, False, "Musique")
    assert "Copié dans votre Google Drive" in msg and "Copié dans votre Google Drive" in str(studio.g["restore_page"]())

    real = subprocess.run
    timeouts = []

    def check_timeout(cmd, *args, timeout=None, **kwargs):
        if cmd[0] == "ffmpeg":
            timeouts.append(timeout)
        return real(cmd, *args, timeout=timeout, **kwargs)

    studio.g["subprocess"] = types.SimpleNamespace(
        run=check_timeout, CalledProcessError=subprocess.CalledProcessError, TimeoutExpired=subprocess.TimeoutExpired
    )
    studio.g["save_track_file"](studio.tmp / "exp", "piste", torch.ones((2, 4410)) * 0.1, 44100, "MP3", True)
    assert timeouts and all(t and t > 0 for t in timeouts)
    intro = "".join(json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"][0]["source"])
    assert "CC BY-NC 4.0" in intro


@pytest.mark.parametrize(
    "bad_tensor",
    [
        torch.zeros((2, 0)),
        torch.tensor([[0.2, float("nan")]]),
        torch.tensor([[0.2, float("inf")]]),
    ],
)
def test_enregistrer_une_piste_vide_ou_invalide_est_refuse(studio, bad_tensor):
    with pytest.raises(studio.g["gr"].Error, match="invalide|vide"):
        studio.g["save_track_file"](studio.tmp / "out", "piste", bad_tensor, 44100, "WAV_24", True)


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://huggingface.co/facebook/DeFormer",
        "https://huggingface.co/facebook/DeFormer/blob/main/README.md",
        "https://huggingface.co/facebook/../autre/modele.pt",
    ],
)
def test_adresse_hugging_face_sans_fichier_pt_refusee(studio, bad_url):
    scope = real_ensure_model(studio)
    scope["load_model"] = lambda *_a, **_k: pytest.fail("chargé malgré tout")
    with pytest.raises(studio.g["gr"].Error, match="Modèle personnalisé"):
        scope["ensure_model"](MODEL, bad_url, True)

