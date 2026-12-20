# Appli Android HUUHUU CHEVAL

Appli autonome : le moteur de calcul est **dans le téléphone**, aucun serveur.

- L'interface est celle de `mobile/static` (Accueil, Top 5, Mes paris).
- Le moteur est le code Python du projet (`src/`), exécuté sur le téléphone par
  [Pyodide](https://pyodide.org) (Python + numpy + pandas en WebAssembly).
- Les modèles CatBoost sont exportés en Python pur par CatBoost lui-même et
  vérifiés : chaque prédiction exportée est identique à l'originale.
- La base SQLite est livrée avec l'appli puis gardée dans le téléphone ; la
  synchro PMU se fait depuis le téléphone (bouton, ou automatiquement au
  lancement si la dernière date de plus de 6 heures). Seuls les Quinté+ sont
  importés sur le téléphone, pour garder des calculs rapides.
- L'entraînement reste sur le PC, comme avec l'ancienne appli.

## Installer l'appli

GitHub fabrique l'APK à chaque modification (onglet **Actions**, « Appli
Android ») et le dépose dans la release
[`appli-android`](../../releases/tag/appli-android). Sur le téléphone, ouvre
cette page (connecté à GitHub), télécharge `HUUHUU-CHEVAL.apk`, puis autorise
l'installation depuis le navigateur quand Android le demande. Les versions
suivantes s'installent par-dessus, sans perdre la base du téléphone.

## Mettre à jour le modèle ou la base livrés

Après un réentraînement sur le PC :

```powershell
.\.venv\Scripts\python.exe -m mobile.preparer_android --embarquer
```

Cela copie la base dans `appli-android/embarque/base.db` et exporte les modèles
dans `appli-android/embarque/modeles/` (l'export échoue si une seule
prédiction diffère de CatBoost). Committez ce dossier et poussez : GitHub
refait l'APK. Au lancement, le téléphone garde sa propre base si elle est plus
récente que celle livrée.

## Construire l'APK sur le PC (facultatif)

Il faut Node.js 24, un JDK 21 et le SDK Android :

```powershell
# distribution Pyodide 314.0.8 décompressée dans pyodide-dist\
python -m mobile.preparer_android --pyodide pyodide-dist\pyodide --sortie appli-android\www
cd appli-android
npm ci
npx cap add android
npm run icones
npx cap open android   # ou : npx cap build android
```

## Signature

`signature/huuhuu-cheval.keystore` signe toutes les versions, pour qu'elles
s'installent les unes par-dessus les autres. Le mot de passe est dans le
workflow : la clé ne sert qu'à cette appli installée à la main, hors Play Store.
