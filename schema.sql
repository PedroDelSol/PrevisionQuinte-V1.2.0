PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS hippodromes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS chevaux (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom TEXT NOT NULL UNIQUE,
    sexe TEXT,
    annee_naissance INTEGER
);

CREATE TABLE IF NOT EXISTS jockeys (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS entraineurs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    nom TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code_source TEXT NOT NULL UNIQUE,
    date_course TEXT NOT NULL,
    heure_depart TEXT,
    hippodrome_id INTEGER NOT NULL,
    discipline TEXT NOT NULL,
    distance INTEGER NOT NULL CHECK (distance > 0),
    type_depart TEXT,
    allocation REAL,
    etat_piste TEXT,
    nombre_partants INTEGER,
    libelle TEXT,
    corde TEXT,
    type_piste TEXT,
    categorie TEXT,
    conditions TEXT,
    est_quinte INTEGER NOT NULL DEFAULT 1,
    FOREIGN KEY (hippodrome_id) REFERENCES hippodromes(id)
);

CREATE INDEX IF NOT EXISTS idx_courses_date
    ON courses(date_course);

CREATE TABLE IF NOT EXISTS participations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL,
    cheval_id INTEGER NOT NULL,
    jockey_id INTEGER,
    entraineur_id INTEGER,
    numero INTEGER NOT NULL,
    position_depart INTEGER,
    age INTEGER,
    poids REAL,
    cote_avant_course REAL,
    classement_final INTEGER,
    temps_course REAL,
    reduction_km REAL,
    disqualifie INTEGER NOT NULL DEFAULT 0 CHECK (disqualifie IN (0, 1)),
    gain REAL,
    musique TEXT,
    valeur_handicap REAL,
    handicap_distance INTEGER,
    nombre_courses_carriere INTEGER,
    nombre_victoires_carriere INTEGER,
    nombre_places_carriere INTEGER,
    gains_carriere REAL,
    gains_annee REAL,
    oeilleres TEXT,
    deferre TEXT,
    avis_entraineur TEXT,
    changement_jockey INTEGER,
    cote_reference REAL,
    evolution_cote REAL,
    engagement INTEGER,
    supplement REAL,
    UNIQUE (course_id, cheval_id),
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE,
    FOREIGN KEY (cheval_id) REFERENCES chevaux(id),
    FOREIGN KEY (jockey_id) REFERENCES jockeys(id),
    FOREIGN KEY (entraineur_id) REFERENCES entraineurs(id)
);

CREATE INDEX IF NOT EXISTS idx_participations_cheval
    ON participations(cheval_id, course_id);

CREATE TABLE IF NOT EXISTS ingestion_payloads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    type_payload TEXT NOT NULL,
    code_source TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    date_collecte TEXT NOT NULL,
    empreinte_sha256 TEXT NOT NULL UNIQUE,
    contenu_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ingestion_payloads_course
    ON ingestion_payloads(code_source, date_collecte);

CREATE TABLE IF NOT EXISTS cotes_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    participation_id INTEGER NOT NULL,
    source TEXT NOT NULL,
    type_cote TEXT NOT NULL,
    cote REAL NOT NULL CHECK (cote > 0),
    date_source TEXT,
    date_collecte TEXT NOT NULL,
    empreinte_sha256 TEXT NOT NULL UNIQUE,
    FOREIGN KEY (participation_id)
        REFERENCES participations(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_cotes_snapshots_participation
    ON cotes_snapshots(participation_id, date_collecte);

CREATE TABLE IF NOT EXISTS meteo_courses (
    course_id INTEGER PRIMARY KEY,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    source TEXT NOT NULL,
    type_prevision TEXT NOT NULL,
    temperature_c REAL,
    humidite_pct REAL,
    precipitation_6h_mm REAL,
    precipitation_24h_mm REAL,
    vent_kmh REAL,
    date_collecte TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL,
    cheval_id INTEGER NOT NULL,
    probabilite_top5 REAL NOT NULL,
    probabilite_victoire REAL,
    score_classement REAL,
    score_final REAL,
    coefficients_json TEXT,
    rang_predit INTEGER NOT NULL,
    niveau_confiance TEXT,
    date_prediction TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    version_modele TEXT,
    est_reconstituee INTEGER NOT NULL DEFAULT 0
        CHECK (est_reconstituee IN (0, 1)),
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE CASCADE,
    FOREIGN KEY (cheval_id) REFERENCES chevaux(id)
);

CREATE INDEX IF NOT EXISTS idx_predictions_course
    ON predictions(course_id, rang_predit);

CREATE TABLE IF NOT EXISTS entrainements_modeles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    version_modele TEXT NOT NULL UNIQUE,
    date_entrainement TEXT NOT NULL,
    moteur TEXT NOT NULL,
    configuration_json TEXT NOT NULL,
    features_json TEXT NOT NULL,
    metriques_json TEXT NOT NULL
);
