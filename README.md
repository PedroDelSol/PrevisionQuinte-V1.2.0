# PrevisionQuinte

`PrevisionQuinte` est un projet Python pédagogique pour préparer un pronostic
Quinté+ à partir de l'historique des partants. Il est prêt à être ouvert dans
Visual Studio 2022 et inclut :

- une base SQLite normalisée ;
- un import de deux fichiers CSV ;
- des variables calculées sur une fenêtre récente configurable et strictement
  antérieure à la course ;
- un CatBoostRanker pour ordonner les chevaux, avec Random Forest comme secours ;
- deux classifieurs CatBoost séparés pour les probabilités Top 5 et victoire ;
- une séparation chronologique apprentissage/optimisation/test ;
- un score secondaire à dix coefficients ajustables sans réentraînement ;
- une optimisation automatique des coefficients sur des courses hors apprentissage ;
- un backtest métier indiquant les vrais Top 5 retrouvés dans les Top 5, 7 et 8 ;
- un contrôle des paris Tiercé, Quarté+ et Quinté+ (ordre, désordre, bonus 3,
  bonus 4 et bonus 4 sur 5) dans le backtest et les archives ;
- des probabilités de finir dans les cinq premiers et de gagner ;
- une sélection principale de cinq chevaux et trois compléments ;
- une interface Streamlit premium, responsive et organisée par vues ;
- une vue détaillée des formules et contributions locales SHAP ;
- une vue d'archives comparant les pronostics sauvegardés aux arrivées réelles ;
- un import automatisé des Quinté+ français et de la météo ECMWF IFS ;
- des instantanés bruts PMU et un historique horodaté des cotes ;
- un générateur fictif isolé, utilisé uniquement par les tests automatisés.

> **Attention :** ce projet reste une base pédagogique et ne constitue ni un
> conseil de pari ni une garantie de gain.

## 1. Ouverture dans Visual Studio 2022

### Prérequis

Dans **Visual Studio Installer**, vérifiez que la charge de travail
**Développement Python** est installée. Installez également Python 3.11 ou 3.12
si Visual Studio ne propose encore aucun interpréteur.

### Procédure

1. Décompressez l'archive dans un dossier où vous avez les droits d'écriture.
2. Ouvrez `PrevisionQuinteV1.2.sln` dans Visual Studio 2022.
3. Dans **Affichage > Autres fenêtres > Environnements Python**, créez un
   environnement virtuel `.venv` pour le projet.
4. Ouvrez **Affichage > Terminal**, puis installez les dépendances :

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

5. Choisissez `.venv` comme environnement Python du projet.
6. Appuyez sur **F5** ou sur le bouton de démarrage.

Le fichier de démarrage `lancer_application.py` ouvre automatiquement
l'application Streamlit dans le navigateur. Au premier lancement, le projet
alimente la base SQLite depuis les sources réelles configurées, puis entraîne
le modèle. L'application n'injecte jamais le jeu fictif des tests.

Si Visual Studio affiche que le type de projet Python n'est pas pris en charge,
ajoutez la charge de travail **Développement Python** avec Visual Studio
Installer, puis rouvrez la solution.

## 2. Lancement depuis un terminal

Depuis le dossier contenant ce README :

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe initialiser.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Pour resynchroniser entièrement les sources réelles et recréer le modèle :

```powershell
.\.venv\Scripts\python.exe -c "from initialiser import initialiser_application; initialiser_application(force=True)"
```

Cette commande réinitialise uniquement la base locale
`data/prevision_quinte.db` du projet, puis la réalimente avec PMU et ECMWF.

## 2 bis. Appli mobile HUUHUU CHEVAL

Le dossier `mobile/` contient une appli web installable (PWA) au look
déjanté : écran d'accueil avec la mascotte, Top 5 / 7 / 8 avec fiche de
chaque cheval, et contrôle Tiercé / Quarté+ / Quinté+ des courses terminées.
Elle ne calcule rien elle-même : elle lit des fichiers JSON produits par le
moteur Python (mêmes fonctions que l'interface Streamlit).

Construire l'appli et ses données dans `site/` :

```powershell
.\.venv\Scripts\python.exe -m mobile.exporter --sortie site
```

L'essayer sur le téléphone, connecté au même Wi-Fi que le PC :

```powershell
.\.venv\Scripts\python.exe lancer_mobile.py
```

puis ouvrir l'adresse `http://192.168.x.x:8000` affichée. Sur le réseau
local (HTTP), le mode hors connexion et l'installation complète ne sont pas
disponibles : Android ne les autorise qu'en HTTPS, ce que fournit la version
en ligne. Une fois en ligne, Chrome sur Android propose « Installer
l'application » : l'icône apparaît sur l'écran d'accueil, l'appli s'ouvre
en plein écran et garde les derniers pronos sans réseau.

## 3. Organisation

```text
PrevisionQuinte/
├── PrevisionQuinteV1.2.sln      Solution Visual Studio 2022
├── PrevisionQuinte.pyproj       Projet Python, démarrage par F5
├── app.py                       Interface Streamlit
├── .streamlit/config.toml       Thème natif de l'interface
├── lancer_application.py        Lanceur Visual Studio
├── initialiser.py               Initialisation automatique
├── config.py                    Chemins et constantes
├── application_config.json      Sources et synchronisation
├── model_config.json            Modèle, horizons et sélection
├── database.py                  Connexion et création SQLite
├── schema.sql                   Schéma relationnel
├── requirements.txt
├── data/
│   ├── courses_exemple.csv
│   ├── participations_exemple.csv
│   └── prevision_quinte.db      Créé lors de l'initialisation
├── models/
│   ├── modele_quinte.joblib     Créé par l'entraînement
│   └── metriques_modele.json
├── src/
│   ├── generer_donnees_exemple.py  Données réservées aux tests
│   ├── import_csv.py
│   ├── import_pmu.py
│   ├── meteo_ecmwf.py
│   ├── features.py
│   ├── scoring.py              Score secondaire, optimisation et backtest
│   ├── paris.py                Contrôle Tiercé / Quarté+ / Quinté+
│   ├── evaluation_variables.py Apport de chaque groupe de variables
│   ├── vue_paris.py            Affichage du contrôle des paris
│   ├── explications.py          Catalogue dynamique des formules
│   ├── entrainement.py
│   ├── prediction.py
│   ├── archives.py              Lecture des pronostics sauvegardés
│   ├── ui.py                    Design system Streamlit
│   ├── vue_archives.py          Comparaison prévision / résultat
│   ├── vue_calculs.py           Explications et contributions SHAP
│   └── vues.py                  Vues principales de l'application
└── tests/
    └── test_pipeline.py
```

## 4. Schéma de la base

Les tables de référence sont :

- `hippodromes`
- `chevaux`
- `jockeys`
- `entraineurs`
- `courses`
- `participations`
- `ingestion_payloads`
- `cotes_snapshots`
- `meteo_courses`
- `predictions`
- `entrainements_modeles`

`participations` est la table centrale : une ligne représente un cheval engagé
dans une course. Le classement reste vide pour une course future. Les clés
étrangères sont activées et une participation est unique pour le couple
course/cheval.

`ingestion_payloads` conserve chaque version distincte des réponses PMU avec
son endpoint, sa date de collecte et son empreinte SHA-256. `cotes_snapshots`
conserve séparément les cotes directes et de référence horodatées. Une
synchronisation ne détruit donc plus l'état précédent du marché.
`entrainements_modeles` enregistre pour chaque version la configuration, la
liste exacte des variables actives et les métriques obtenues.

## 5. Formats CSV attendus

Les CSV fournis utilisent le point-virgule et l'encodage UTF-8 avec BOM. Le
séparateur virgule est aussi détecté automatiquement.

### `courses_exemple.csv`

Colonnes obligatoires :

```text
code_source;date_course;hippodrome;discipline;distance;type_depart;
allocation;etat_piste;nombre_partants
```

`code_source` doit identifier durablement une course. `date_course` doit suivre
le format ISO `AAAA-MM-JJ`.

### `participations_exemple.csv`

Colonnes attendues :

```text
code_source;nom_cheval;sexe;annee_naissance;jockey;entraineur;numero;
position_depart;age;poids;cote_avant_course;classement_final;temps_course;
reduction_km;disqualifie;gain
```

Pour les futurs partants, laissez `classement_final`, `temps_course`,
`reduction_km` et `gain` vides. `disqualifie` vaut `0` ou `1`.

L'import met à jour les courses déjà connues grâce à `code_source` et ne crée
pas de doublon pour un même cheval dans une même course.

## 6. Commandes utiles

Synchroniser 30 jours de Quinté+ et les prochains programmes publiés :

```powershell
.\.venv\Scripts\python.exe -m src.import_pmu --jours 30 --jours-futurs 7
.\.venv\Scripts\python.exe -m src.meteo_ecmwf --jours 30 --jours-futurs 7
```

Rattraper toutes les courses restées sans résultat (par exemple après
plusieurs jours sans ouvrir l'application) :

```powershell
.\.venv\Scripts\python.exe -m src.import_pmu --rattraper
```

L'application fait aussi ce rattrapage automatiquement à la première
synchronisation après son démarrage (dans la limite de
`jours_rattrapage_maximum`, 150 jours par défaut), puis revérifie les deux
derniers jours au plus une fois par quart d'heure.

Par défaut (`perimetre_import` = `"toutes"` dans `application_config.json`),
l'import récupère **toutes les courses françaises** du programme PMU, et pas
seulement les Quinté+. Le modèle apprend ainsi l'historique complet des
chevaux, jockeys et entraîneurs. Les pronostics, les archives et les
backtests ne portent que sur les Quinté+ (colonne `est_quinte`). Les réponses
brutes ne sont archivées que pour les Quinté+, sinon la base grossirait de
plusieurs centaines de Mo.

Premier remplissage conseillé (environ 40 courses par jour, à lancer une fois,
cela peut prendre une demi-heure) :

```powershell
.\.venv\Scripts\python.exe -m src.import_pmu --toutes-courses --jours 150 --jours-futurs 7
.\.venv\Scripts\python.exe -m src.entrainement
```

Importer manuellement des CSV :

```powershell
.\.venv\Scripts\python.exe -m src.import_csv
```

Entraîner le modèle :

```powershell
.\.venv\Scripts\python.exe -m src.entrainement
```

Produire le pronostic de la première course sans résultat :

```powershell
.\.venv\Scripts\python.exe -m src.prediction
```

Les pronostics ouverts dans l'interface sont automatiquement sauvegardés dans
la table `predictions`. L'onglet **Archives** permet ensuite de les revoir et de
les comparer à l'arrivée réelle. Une course passée qui n'avait pas été
enregistrée peut y être recalculée ; elle reste signalée comme
**reconstituée**, car elle utilise le modèle actuellement installé.

Lancer les tests :

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

## 7. Variables du modèle

Le modèle utilise les données connues avant la course :

- cheval, jockey/driver, entraîneur et hippodrome ;
- discipline, distance, départ, piste, numéro et position ;
- âge, poids, cote disponible avant le départ et allocation ;
- musique PMU, régularité, progression et risque de faute ;
- valeur handicap, gains et niveau moyen des adversaires ;
- corde, surface, catégorie, déferrage et œillères ;
- évolution de cote et probabilité implicite du marché ;
- jours depuis la dernière course ;
- nombre de courses disponibles dans la fenêtre récente configurée ;
- rang moyen et meilleur rang dans cette fenêtre ;
- forme et classement récents pondérés par `exp(-jours / 60)` ;
- taux de Top 5, de victoire et de disqualification ;
- cote et distance moyennes récentes ;
- réussite passée du jockey et de l'entraîneur ;
- rang et écart de forme relatifs aux concurrents de la course ;
- âge et gains relatifs au peloton ;
- aptitudes antérieures au type et à l'état de la piste ;
- température, humidité, vent et précipitations ECMWF sur 6 et 24 heures.

Les horizons, hyperparamètres, cibles, tailles de sélection et désactivations
de variables sont configurés dans `model_config.json`. Les endpoints,
identifiants de source, délais et périodes de synchronisation sont configurés
dans `application_config.json`. Les chevaux, courses, hippodromes,
coordonnées, cotes, météo et résultats viennent tous des flux dynamiques.

CatBoost apprend toujours ses variables et interactions sans coefficient manuel.
Après sa prédiction, une couche indépendante combine dix scores normalisés :
Ranker, forme, jockey, entraîneur, distance, hippodrome, terrain, poids,
régularité et marché. Les coefficients peuvent être simulés dans la barre
latérale sans réentraînement. Le bouton **Optimiser automatiquement** rappelle
les poids recherchés sur une période chronologique qui n'a pas servi à ajuster
le modèle. Une part minimale de 35 % est conservée pour le Ranker afin d'éviter
un réglage extrême sur un historique limité.

Le réentraînement utilise trois périodes distinctes : les courses anciennes
pour apprendre, les suivantes pour optimiser les coefficients et les plus
récentes pour le backtest final. La vue **Modèle** affiche la distribution de
0/5 à 5/5 ainsi que les moyennes obtenues dans les sélections Top 5, Top 7 et
Top 8.

Le code décale chaque historique d'une course avant le calcul. Le résultat de
la course à prédire n'entre donc jamais dans ses propres variables.

Dans l'interface, la vue **Calculs détaillés** permet de sélectionner un
partant et affiche :

- la valeur exacte de chaque variable transmise au modèle ;
- sa formule symbolique, son application numérique et sa source ;
- les variables actives, écartées ou manquantes ;
- la formule dynamique du score de confiance ;
- les contributions SHAP Top 5 ou victoire ;
- le contrôle `sigmoïde(biais + somme SHAP) = probabilité CatBoost`.

Le catalogue s'adapte automatiquement aux horizons de `model_config.json`.

### Correspondance avec le modèle métier

Les familles de facteurs demandées sont reliées aux données dynamiques ainsi :

- forme, régularité, progression et fautes : musique PMU et historique décalé ;
- niveau et opposition : catégorie, allocation, gains et niveau relatif du lot ;
- distance, piste et terrain : aptitudes historiques, surface, corde et état ;
- poids et handicap : poids, variation, valeur et recul/rendement de distance ;
- jockey/driver et entraîneur : réussite antérieure globale et contextuelle ;
- numéro/départ : place à la corde, position relative et mode de départ ;
- équipement : œillères, déferrage et changement depuis la sortie précédente ;
- marché : cote directe, cote de référence, évolution et rang relatif ;
- vitesse et fraîcheur : temps antérieurs normalisés et jours depuis la sortie ;
- météo : température, pluie, humidité et vent ECMWF ;
- qualité : taux de champs pré-course effectivement disponibles.

Les facteurs que la source ne fournit pas de manière fiable avant le départ,
comme un scénario de course détaillé ou des temps intermédiaires complets, ne
sont pas inventés. Ils restent absents jusqu'à ce qu'une source dynamique et
horodatée soit ajoutée.

### Modèle sans cote et validation glissante

Quand moins de la moitié des partants ont une cote (pronostic de la veille
ou du matin, réglage `couverture_cote_minimale`), le pronostic utilise un
second jeu de modèles entraîné sans les variables de cote. La vue
**Vue d'ensemble** le signale.

Les probabilités affichées sont remises à l'échelle de la course : la somme
des probabilités de victoire vaut 100 % et celle des Top 5 vaut 5. La vue
**Calculs détaillés** décompose la probabilité brute de CatBoost avec SHAP.

La vue **Modèle** affiche une validation glissante : le ranker est réentraîné
et testé sur plusieurs périodes successives, et comparé au classement par la
cote seule sur les mêmes courses.

### Mesurer l'apport d'un groupe de variables

```powershell
.\.venv\Scripts\python.exe -m src.evaluation_variables
```

Le script compare, en validation glissante moyennée sur trois graines, le
ranker avec les variables de base, avec chaque groupe ajouté en V1.3
(`NOUVELLES_FEATURES` dans `src/features.py`) et avec toutes les variables,
puis le classement par la cote seule. Un écart inférieur à deux fois sa
marge (±) n'est pas significatif.

## 8. Limites et prochaines améliorations

L'historique d'entraînement est configuré sur 365 jours, mais la profondeur
réelle dépend des courses présentes dans SQLite. Il faut documenter les
conditions d'utilisation des sources, surveiller les valeurs manquantes et
comparer séparément les disciplines avant toute interprétation des scores.

Les améliorations naturelles sont la calibration des probabilités, une
validation glissante par date, des modèles séparés par discipline lorsque le
volume le permettra, le Quinté désordre et la comparaison systématique avec un
classement fondé uniquement sur les cotes.
