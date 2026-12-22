"""Tests de l'atelier DeFormer Studio, exécutés sur le code réel du notebook.

La cellule est chargée sur CPU, sans Colab ni GPU, avec un petit modèle DeFormer
aux poids aléatoires. Ces tests ne prouvent ni la qualité audio, ni la vitesse,
ni la tenue en VRAM : ces points se mesurent dans Colab.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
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
    source = source.split("# --- Démarrage ---")[0].split("gr.close_all()")[0]
    source = source.replace("/content/", f"{tmp_path}/content/")
    drive_root = tmp_path / "content/drive/MyDrive"
    drive_root.mkdir(parents=True)
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(mount=lambda *_a, **_k: None)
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


def upload(s, path, start=0, end=0, sr_mode=KEEP_SR):
    return s.g["on_file_uploaded"](path, sr_mode, ISOLATE, [], MODEL, 0.5, start, end)


def separate(s, preset=ISOLATE, start=0, end=0):
    s.g["run_separation"](preset, [], MODEL, "", True, 0.5, 1, True, "float32", start, end)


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
        run=broken, CalledProcessError=subprocess.CalledProcessError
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
    assert path.exists() and path.parent.name == "mixes"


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


def test_frequence_modifiee_apres_le_depot_est_prise_en_compte(studio):
    config = studio.g["demo"].config
    sr_id = next(
        c["id"]
        for c in config["components"]
        if c["props"].get("label") == "Fréquence d'échantillonnage"
    )
    assert any(
        (sr_id, "change") in [tuple(t) for t in d["targets"]]
        for d in config["dependencies"]
    )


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
    s.g["start_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "float32", 0, 0)
    for _ in range(600):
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
    assert html.count("essai=") == 1 and html.index("essai=") < html.index("</head>")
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
    assert re.search(r'"root_path": colab_root_path\(', cell_source())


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
    updates = studio.g["reset_page"]()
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
    assert re.search(r"DeFormer\.git@[0-9a-f]{40}", cell_source())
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
    studio.g["run_separation"](ISOLATE, [], MODEL, "", True, 0.5, 1, True, "auto", 0, 0)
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


def test_modele_personnalise_valide_est_charge(studio, tiny_model):
    path = studio.tmp / "mon.pt"
    path.write_bytes(b"x")
    scope, loaded = real_ensure_model(studio), []
    scope["load_model"] = lambda p, **_k: loaded.append(str(p)) or tiny_model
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
