Intégration continue
Le projet utilise GitHub Actions pour exécuter automatiquement Ruff et pytest.
Le projet utilise GitHub Actions pour contrôler automatiquement la qualité du code.

À chaque Pull Request vers main, le workflow CI :

récupère le code;
installe uv et Python 3.12;
installe le projet et ses dépendances;
vérifie le code avec Ruff;
exécute les tests avec pytest.
Les changements sont fusionnés dans main seulement après la réussite des contrôles.
