"""Importe les Quinté+ français récents depuis le flux JSON utilisé par PMU.fr."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from config import APP_CONFIG, DB_PATH
from database import connexion, initialiser_base

JOURNAL = logging.getLogger(__name__)


PMU_CONFIG = APP_CONFIG["sources"]["pmu"]
SYNCHRONISATION_CONFIG = APP_CONFIG["synchronisation"]
BASE_URL = str(PMU_CONFIG["url_programme"]).rstrip("/")
SPECIALISATION = str(PMU_CONFIG["specialisation"])
SOURCE = str(PMU_CONFIG["nom"])
DELAI_REQUETE = int(PMU_CONFIG["delai_requete_secondes"])
TELECHARGEMENTS_PARALLELES = int(PMU_CONFIG["telechargements_paralleles"])
# « quinte » : uniquement les Quinté+ ; « toutes » : toutes les courses
# françaises du programme, pour connaître l'historique complet des chevaux.
PERIMETRE_IMPORT = str(PMU_CONFIG.get("perimetre_import", "quinte"))
# Les réponses brutes ne sont archivées que pour les Quinté+, sinon la base
# grossirait de plusieurs centaines de Mo.
ARCHIVER_TOUTES_LES_REPONSES = bool(
    PMU_CONFIG.get("archiver_reponses_toutes_courses", False)
)
HEADERS = {
    "Accept": "application/json",
    "User-Agent": str(PMU_CONFIG["user_agent"]),
}


def _json(url: str) -> dict[str, Any] | None:
    requete = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(requete, timeout=DELAI_REQUETE) as reponse:
            contenu = reponse.read()
            if not contenu.strip():
                return None
            try:
                return json.loads(contenu)
            except json.JSONDecodeError:
                # Le service renvoie parfois une réponse vide ou HTML lorsque
                # le programme d'une date future n'est pas encore publié.
                return None
    except urllib.error.HTTPError as erreur:
        if erreur.code == 404:
            return None
        raise


def _programme(
    jour: date,
    perimetre: str | None = None,
) -> list[dict[str, Any]]:
    code_date = jour.strftime("%d%m%Y")
    parametres = urllib.parse.urlencode({"specialisation": SPECIALISATION})
    endpoint = f"{BASE_URL}/{code_date}?{parametres}"
    donnees = _json(endpoint)
    if not donnees:
        return []

    perimetre = perimetre or PERIMETRE_IMPORT
    courses_quinte: list[dict[str, Any]] = []
    for reunion in donnees["programme"].get("reunions", []):
        if reunion.get("pays", {}).get("code") != PMU_CONFIG["code_pays"]:
            continue
        for course in reunion.get("courses", []):
            est_quinte = any(
                pari.get("typePari") == PMU_CONFIG["type_pari_quinte"]
                for pari in course.get("paris", [])
            )
            if est_quinte or perimetre == "toutes":
                courses_quinte.append(
                    {
                        "est_quinte": bool(est_quinte),
                        "jour": jour,
                        "reunion": int(reunion["numOfficiel"]),
                        "course": int(course["numOrdre"]),
                        "hippodrome": reunion["hippodrome"]["libelleCourt"],
                        "donnees": course,
                        "programme_endpoint": endpoint,
                    }
                )
    return courses_quinte


def _participants(course: dict[str, Any]) -> dict[str, Any]:
    code_date = course["jour"].strftime("%d%m%Y")
    endpoint = (
        f"{BASE_URL}/{code_date}/R{course['reunion']}/C{course['course']}"
        "/participants?"
        + urllib.parse.urlencode({"specialisation": SPECIALISATION})
    )
    donnees = _json(endpoint)
    if not donnees:
        raise RuntimeError(
            f"Partants indisponibles pour {code_date} "
            f"R{course['reunion']}C{course['course']}."
        )
    course["participants"] = donnees.get("participants", [])
    course["participants_payload"] = donnees
    course["participants_endpoint"] = endpoint
    return course


def _programme_sans_echec(
    jour: date,
    perimetre: str | None = None,
) -> list[dict[str, Any]]:
    """Programme d'une date ; une erreur réseau n'arrête pas tout l'import."""
    try:
        return _programme(jour, perimetre)
    except Exception as erreur:  # noqa: BLE001 - réseau ou format inattendu
        JOURNAL.warning("Programme PMU du %s ignoré : %s", jour, erreur)
        return []


def _participants_sans_echec(course: dict[str, Any]) -> dict[str, Any] | None:
    """Partants d'une course ; la course est ignorée si la source échoue."""
    try:
        return _participants(course)
    except Exception as erreur:  # noqa: BLE001 - réseau ou format inattendu
        JOURNAL.warning(
            "Partants PMU du %s R%sC%s ignorés : %s",
            course["jour"],
            course["reunion"],
            course["course"],
            erreur,
        )
        return None


def telecharger_quintes(
    date_fin: date,
    jours: int,
    jours_futurs: int = 0,
    perimetre: str | None = None,
) -> list[dict[str, Any]]:
    """Télécharge l'historique récent et les prochains Quinté+ publiés.

    Une date ou une course que la source ne renvoie pas est ignorée au lieu
    d'interrompre tout l'import. Comme elle reste sans résultat dans la base,
    elle sera retentée par la synchronisation suivante (voir
    ``jours_a_rattraper``).
    """
    dates = [date_fin - timedelta(days=decalage) for decalage in range(jours)]
    dates.extend(
        date_fin + timedelta(days=decalage)
        for decalage in range(1, jours_futurs + 1)
    )
    with ThreadPoolExecutor(max_workers=TELECHARGEMENTS_PARALLELES) as pool:
        programmes = list(
            pool.map(lambda jour: _programme_sans_echec(jour, perimetre), dates)
        )
    courses = [course for programme in programmes for course in programme]
    with ThreadPoolExecutor(max_workers=TELECHARGEMENTS_PARALLELES) as pool:
        courses = [
            course
            for course in pool.map(_participants_sans_echec, courses)
            if course is not None
        ]
    return sorted(courses, key=lambda item: item["jour"])


def jours_a_rattraper(
    db_path: Path | str = DB_PATH,
    date_fin: date | None = None,
    minimum: int = int(SYNCHRONISATION_CONFIG["jours_recherche_automatique"]),
    maximum: int = int(SYNCHRONISATION_CONFIG["jours_rattrapage_maximum"]),
) -> int:
    """Nombre de jours à revérifier pour ne laisser aucun trou dans la base.

    On repart de la plus ancienne course passée encore sans résultat, ou à
    défaut du lendemain de la dernière course terminée. Avant, la
    synchronisation automatique ne regardait que les deux derniers jours :
    si l'application restait fermée une semaine, les résultats de cette
    semaine n'étaient jamais récupérés.
    """
    date_fin = date_fin or date.today()
    requete = """
        SELECT
            (SELECT MIN(c.date_course) FROM courses c
              WHERE c.date_course < :aujourdhui
                AND c.est_quinte = 1
                AND NOT EXISTS (
                    SELECT 1 FROM participations p
                    WHERE p.course_id = c.id
                      AND p.classement_final IS NOT NULL
                )) AS premiere_sans_resultat,
            (SELECT MAX(c.date_course) FROM courses c
              WHERE c.est_quinte = 1 AND EXISTS (
                    SELECT 1 FROM participations p
                    WHERE p.course_id = c.id
                      AND p.classement_final IS NOT NULL
                )) AS derniere_terminee
    """
    try:
        with connexion(db_path) as conn:
            ligne = conn.execute(
                requete, {"aujourdhui": date_fin.isoformat()}
            ).fetchone()
    except sqlite3.DatabaseError:
        return maximum
    if ligne is None:
        return maximum
    if ligne["premiere_sans_resultat"]:
        depart = date.fromisoformat(ligne["premiere_sans_resultat"])
    elif ligne["derniere_terminee"]:
        depart = date.fromisoformat(ligne["derniere_terminee"]) + timedelta(days=1)
    else:
        return maximum
    jours = (date_fin - depart).days + 1
    return max(minimum, min(maximum, jours))


def _id_dimension(conn: sqlite3.Connection, table: str, nom: str) -> int:
    conn.execute(f"INSERT OR IGNORE INTO {table}(nom) VALUES (?)", (nom,))
    ligne = conn.execute(
        f"SELECT id FROM {table} WHERE nom = ?", (nom,)
    ).fetchone()
    if ligne is None:
        raise RuntimeError(f"Impossible de créer {nom!r} dans {table}.")
    return int(ligne[0])


def _sexe(valeur: str | None) -> str | None:
    texte = (valeur or "").upper()
    if "HONGRE" in texte:
        return "H"
    if "FEMELLE" in texte or "JUMENT" in texte:
        return "F"
    if texte:
        return "M"
    return None


def _discipline(valeur: str | None) -> str:
    correspondances = {
        "ATTELE": "Trot attelé",
        "TROT_ATTELE": "Trot attelé",
        "MONTE": "Trot monté",
        "TROT_MONTE": "Trot monté",
        "PLAT": "Plat",
        "HAIE": "Haies",
        "HAIES": "Haies",
        "STEEPLECHASE": "Steeple-chase",
        "CROSS_COUNTRY": "Cross-country",
        "OBSTACLE": "Obstacle",
    }
    texte = (valeur or "INCONNUE").upper()
    return correspondances.get(texte, texte.replace("_", " ").title())


def _poids(participant: dict[str, Any]) -> float | None:
    valeur = participant.get("handicapPoids")
    if valeur is None:
        valeur = participant.get("poidsConditionMonte")
    if valeur is None:
        return None
    poids = float(valeur)
    return poids / 10 if poids > 200 else poids


def _cote(participant: dict[str, Any]) -> float | None:
    rapport = participant.get("dernierRapportDirect") or {}
    valeur = rapport.get("rapport")
    return float(valeur) if valeur is not None else None


def _cote_reference(participant: dict[str, Any]) -> float | None:
    rapport = participant.get("dernierRapportReference") or {}
    valeur = rapport.get("rapport")
    return float(valeur) if valeur is not None else None


def _euros_depuis_centimes(valeur: Any) -> float | None:
    return float(valeur) / 100 if valeur is not None else None


def _texte_categoriel(valeur: Any) -> str | None:
    if valeur is None:
        return None
    if isinstance(valeur, (dict, list)):
        return json.dumps(valeur, ensure_ascii=False, sort_keys=True)
    return str(valeur)


def _booleen_optionnel(donnees: dict[str, Any], cle: str) -> int | None:
    if cle not in donnees or donnees[cle] is None:
        return None
    return int(bool(donnees[cle]))


def _date_source_rapport(rapport: dict[str, Any]) -> str | None:
    """Normalise l'horodatage fourni par la source de cote."""
    valeur = rapport.get("dateRapport")
    if valeur is None:
        return None
    if isinstance(valeur, (int, float)):
        secondes = float(valeur)
        if secondes > 10_000_000_000:
            secondes /= 1000
        return datetime.fromtimestamp(secondes, tz=timezone.utc).isoformat()
    return str(valeur)


def _empreinte(*valeurs: Any) -> str:
    contenu = json.dumps(
        valeurs,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(contenu.encode("utf-8")).hexdigest()


def _enregistrer_payload(
    conn: sqlite3.Connection,
    code_source: str,
    type_payload: str,
    endpoint: str,
    payload: Any,
) -> int:
    contenu = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    curseur = conn.execute(
        """
        INSERT OR IGNORE INTO ingestion_payloads(
            source, type_payload, code_source, endpoint, date_collecte,
            empreinte_sha256, contenu_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            SOURCE,
            type_payload,
            code_source,
            endpoint,
            datetime.now(timezone.utc).isoformat(),
            _empreinte(SOURCE, type_payload, code_source, contenu),
            contenu,
        ),
    )
    return max(curseur.rowcount, 0)


def _enregistrer_cote(
    conn: sqlite3.Connection,
    participation_id: int,
    type_cote: str,
    rapport: dict[str, Any],
) -> int:
    valeur = rapport.get("rapport")
    if valeur is None or float(valeur) <= 0:
        return 0
    cote = float(valeur)
    date_source = _date_source_rapport(rapport)
    curseur = conn.execute(
        """
        INSERT OR IGNORE INTO cotes_snapshots(
            participation_id, source, type_cote, cote, date_source,
            date_collecte, empreinte_sha256
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            participation_id,
            SOURCE,
            type_cote,
            cote,
            date_source,
            datetime.now(timezone.utc).isoformat(),
            _empreinte(
                SOURCE,
                participation_id,
                type_cote,
                cote,
                date_source,
            ),
        ),
    )
    return max(curseur.rowcount, 0)


def _heure_depart(course: dict[str, Any]) -> str | None:
    valeur = course.get("heureDepart")
    if valeur is None:
        return None
    instant = datetime.fromtimestamp(float(valeur) / 1000, tz=timezone.utc)
    return instant.astimezone(ZoneInfo("Europe/Paris")).isoformat(timespec="minutes")


def importer_quintes(
    courses: list[dict[str, Any]],
    db_path: Path | str = DB_PATH,
    remplacer: bool = False,
) -> dict[str, int]:
    """Insère les courses téléchargées et remplace les données si demandé."""
    db_path = Path(db_path)
    initialiser_base(db_path)

    with connexion(db_path) as conn:
        if remplacer:
            conn.execute("DELETE FROM cotes_snapshots")
            conn.execute("DELETE FROM ingestion_payloads")
            conn.execute("DELETE FROM predictions")
            conn.execute("DELETE FROM participations")
            conn.execute("DELETE FROM courses")
            conn.execute("DELETE FROM chevaux")
            conn.execute("DELETE FROM jockeys")
            conn.execute("DELETE FROM entraineurs")
            conn.execute("DELETE FROM hippodromes")

        nombre_participations = 0
        nombre_payloads = 0
        nombre_cotes = 0
        for item in courses:
            course = item["donnees"]
            participants = [
                participant
                for participant in item["participants"]
                if participant.get("statut") != "NON_PARTANT"
            ]
            code_source = (
                f"PMU-{item['jour']:%Y%m%d}-"
                f"R{item['reunion']}C{item['course']}"
            )
            est_quinte = bool(item.get("est_quinte", True))
            if est_quinte or ARCHIVER_TOUTES_LES_REPONSES:
                nombre_payloads += _enregistrer_payload(
                    conn,
                    code_source,
                    "course",
                    str(item.get("programme_endpoint") or BASE_URL),
                    course,
                )
                nombre_payloads += _enregistrer_payload(
                    conn,
                    code_source,
                    "participants",
                    str(item.get("participants_endpoint") or BASE_URL),
                    item.get("participants_payload")
                    or {"participants": item["participants"]},
                )
            hippodrome_id = _id_dimension(
                conn, "hippodromes", item["hippodrome"].strip()
            )
            penetrometre = course.get("penetrometre") or {}
            etat_piste = (
                penetrometre.get("intitule")
                or course.get("typePiste")
                or None
            )
            discipline = _discipline(
                course.get("discipline") or course.get("specialite")
            )
            type_depart = course.get("modeDepart")
            if not type_depart and discipline == "Plat":
                type_depart = "Stalles"

            conn.execute(
                """
                INSERT INTO courses(
                    code_source, date_course, heure_depart, hippodrome_id,
                    discipline, distance, type_depart, allocation, etat_piste,
                    nombre_partants, libelle, corde, type_piste, categorie,
                    conditions, est_quinte
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code_source) DO UPDATE SET
                    date_course = excluded.date_course,
                    heure_depart = excluded.heure_depart,
                    hippodrome_id = excluded.hippodrome_id,
                    discipline = excluded.discipline,
                    distance = excluded.distance,
                    type_depart = excluded.type_depart,
                    allocation = excluded.allocation,
                    etat_piste = excluded.etat_piste,
                    nombre_partants = excluded.nombre_partants,
                    libelle = excluded.libelle,
                    corde = excluded.corde,
                    type_piste = excluded.type_piste,
                    categorie = excluded.categorie,
                    conditions = excluded.conditions,
                    est_quinte = MAX(courses.est_quinte, excluded.est_quinte)
                """,
                (
                    code_source,
                    item["jour"].isoformat(),
                    _heure_depart(course),
                    hippodrome_id,
                    discipline,
                    int(course["distance"]),
                    type_depart,
                    course.get("montantPrix"),
                    etat_piste,
                    len(participants),
                    course.get("libelle"),
                    course.get("corde"),
                    course.get("typePiste"),
                    course.get("categorieParticularite"),
                    course.get("conditions"),
                    int(est_quinte),
                ),
            )
            course_id = int(
                conn.execute(
                    "SELECT id FROM courses WHERE code_source = ?", (code_source,)
                ).fetchone()[0]
            )
            course_terminee = bool(
                course.get("arriveeDefinitive")
                or str(course.get("statut", "")).startswith("ARRIVEE_DEFINITIVE")
            )

            for participant in participants:
                nom_cheval = participant["nom"].strip()
                age = participant.get("age")
                annee_naissance = item["jour"].year - int(age) if age else None
                conn.execute(
                    """
                    INSERT INTO chevaux(nom, sexe, annee_naissance)
                    VALUES (?, ?, ?)
                    ON CONFLICT(nom) DO UPDATE SET
                        sexe = COALESCE(excluded.sexe, chevaux.sexe),
                        annee_naissance = COALESCE(
                            excluded.annee_naissance, chevaux.annee_naissance
                        )
                    """,
                    (nom_cheval, _sexe(participant.get("sexe")), annee_naissance),
                )
                cheval_id = int(
                    conn.execute(
                        "SELECT id FROM chevaux WHERE nom = ?", (nom_cheval,)
                    ).fetchone()[0]
                )
                jockey_id = _id_dimension(
                    conn, "jockeys", (participant.get("driver") or "INCONNU").strip()
                )
                entraineur_id = _id_dimension(
                    conn,
                    "entraineurs",
                    (participant.get("entraineur") or "INCONNU").strip(),
                )
                classement = participant.get("ordreArrivee")
                non_classe = course_terminee and classement is None
                cote_directe = _cote(participant)
                cote_reference = _cote_reference(participant)
                evolution_cote = (
                    (cote_directe - cote_reference) / cote_reference
                    if cote_directe is not None
                    and cote_reference is not None
                    and cote_reference > 0
                    else None
                )
                gains = participant.get("gainsParticipant") or {}

                conn.execute(
                    """
                    INSERT INTO participations(
                        course_id, cheval_id, jockey_id, entraineur_id, numero,
                        position_depart, age, poids, cote_avant_course,
                        classement_final, temps_course, reduction_km,
                        disqualifie, gain, musique, valeur_handicap,
                        handicap_distance, nombre_courses_carriere,
                        nombre_victoires_carriere, nombre_places_carriere,
                        gains_carriere, gains_annee, oeilleres, deferre,
                        avis_entraineur, changement_jockey, cote_reference,
                        evolution_cote, engagement, supplement
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    ON CONFLICT(course_id, cheval_id) DO UPDATE SET
                        jockey_id = excluded.jockey_id,
                        entraineur_id = excluded.entraineur_id,
                        numero = excluded.numero,
                        position_depart = excluded.position_depart,
                        age = excluded.age,
                        poids = excluded.poids,
                        cote_avant_course = excluded.cote_avant_course,
                        classement_final = excluded.classement_final,
                        temps_course = excluded.temps_course,
                        reduction_km = excluded.reduction_km,
                        disqualifie = excluded.disqualifie,
                        gain = excluded.gain,
                        musique = excluded.musique,
                        valeur_handicap = excluded.valeur_handicap,
                        handicap_distance = excluded.handicap_distance,
                        nombre_courses_carriere = excluded.nombre_courses_carriere,
                        nombre_victoires_carriere = excluded.nombre_victoires_carriere,
                        nombre_places_carriere = excluded.nombre_places_carriere,
                        gains_carriere = excluded.gains_carriere,
                        gains_annee = excluded.gains_annee,
                        oeilleres = excluded.oeilleres,
                        deferre = excluded.deferre,
                        avis_entraineur = excluded.avis_entraineur,
                        changement_jockey = excluded.changement_jockey,
                        cote_reference = excluded.cote_reference,
                        evolution_cote = excluded.evolution_cote,
                        engagement = excluded.engagement,
                        supplement = excluded.supplement
                    """,
                    (
                        course_id,
                        cheval_id,
                        jockey_id,
                        entraineur_id,
                        int(participant["numPmu"]),
                        participant.get("placeCorde"),
                        age,
                        _poids(participant),
                        cote_directe,
                        classement,
                        participant.get("tempsObtenu"),
                        participant.get("reductionKilometrique"),
                        int(non_classe),
                        None,
                        participant.get("musique"),
                        participant.get("handicapValeur"),
                        participant.get("handicapDistance"),
                        participant.get("nombreCourses"),
                        participant.get("nombreVictoires"),
                        participant.get("nombrePlaces"),
                        _euros_depuis_centimes(gains.get("gainsCarriere")),
                        _euros_depuis_centimes(gains.get("gainsAnneeEnCours")),
                        _texte_categoriel(participant.get("oeilleres")),
                        _texte_categoriel(participant.get("deferre")),
                        _texte_categoriel(participant.get("avisEntraineur")),
                        _booleen_optionnel(participant, "driverChange"),
                        cote_reference,
                        evolution_cote,
                        _booleen_optionnel(participant, "engagement"),
                        participant.get("supplement"),
                    ),
                )
                participation_id = int(
                    conn.execute(
                        """
                        SELECT id
                        FROM participations
                        WHERE course_id = ? AND cheval_id = ?
                        """,
                        (course_id, cheval_id),
                    ).fetchone()[0]
                )
                nombre_cotes += _enregistrer_cote(
                    conn,
                    participation_id,
                    "directe",
                    participant.get("dernierRapportDirect") or {},
                )
                nombre_cotes += _enregistrer_cote(
                    conn,
                    participation_id,
                    "reference",
                    participant.get("dernierRapportReference") or {},
                )
                nombre_participations += 1

    return {
        "courses": len(courses),
        "participations": nombre_participations,
        "payloads": nombre_payloads,
        "cotes_snapshots": nombre_cotes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Télécharge et importe les Quinté+ français récents."
    )
    parser.add_argument(
        "--jours",
        type=int,
        default=int(SYNCHRONISATION_CONFIG["jours_historique"]),
    )
    parser.add_argument(
        "--jours-futurs",
        type=int,
        default=int(SYNCHRONISATION_CONFIG["jours_futurs"]),
        help="Nombre de prochains jours à rechercher dans le programme PMU.",
    )
    parser.add_argument("--date-fin", type=date.fromisoformat, default=date.today())
    parser.add_argument("--base", type=Path, default=DB_PATH)
    parser.add_argument(
        "--toutes-courses",
        action="store_true",
        help=(
            "Importe toutes les courses françaises, pas seulement les Quinté+ "
            "(par défaut : réglage perimetre_import)."
        ),
    )
    parser.add_argument(
        "--rattraper",
        action="store_true",
        help="Remonte jusqu'à la plus ancienne course sans résultat (ignore --jours).",
    )
    parser.add_argument(
        "--remplacer",
        action="store_true",
        help="Supprime toutes les données existantes avant l'import.",
    )
    args = parser.parse_args()
    if args.jours < 1:
        parser.error("--jours doit être supérieur ou égal à 1")
    if args.jours_futurs < 0:
        parser.error("--jours-futurs doit être supérieur ou égal à 0")

    jours = (
        jours_a_rattraper(args.base, args.date_fin)
        if args.rattraper
        else args.jours
    )
    print(f"Vérification de {jours} jours de programme PMU…")
    courses = telecharger_quintes(
        args.date_fin,
        jours,
        jours_futurs=args.jours_futurs,
        perimetre="toutes" if args.toutes_courses else None,
    )
    compteurs = importer_quintes(courses, args.base, remplacer=args.remplacer)
    print(
        f"Import PMU terminé : {compteurs['courses']} courses, "
        f"{compteurs['participations']} participations, "
        f"{compteurs['payloads']} nouveaux instantanés bruts et "
        f"{compteurs['cotes_snapshots']} nouvelles cotes horodatées."
    )


if __name__ == "__main__":
    main()
