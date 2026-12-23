# Options asiatiques sous Heston par *differential learning*

*[English version](README.en.md)*

Un réseau de neurones price une option asiatique sous volatilité stochastique et donne ses 8 sensibilités en **0,1 µs par option** (par lots d'un million, sur une RTX 3090). C'est **29 000 à 78 000 fois plus rapide** qu'un Monte Carlo optimisé de même précision pour le prix, et 96 000 à 244 000 fois pour le prix avec ses 8 dérivées, selon la graine d'entraînement. Face à une bonne approximation par Fourier, le rapport est d'environ 10 000.

Troisième projet d'une série, après [Black-Scholes](https://github.com/Fabichon/deep-pricing-black-scholes) et les [options asiatiques](https://github.com/Fabichon/deep-pricing-asian-options).

## La question

La méthode de Huge et Savine (2020) entraîne un réseau sur **un seul chemin simulé par option**, à condition de lui donner aussi les dérivées de ce chemin. À temps de calcul égal, vaut-il mieux cela, ou moins d'options mais bien pricées ?

**Réponse courte :**

- Avec un seul chemin par option et des labels peu coûteux, apprendre les dérivées **divise l'erreur de prix par 2,8 à 3,1**.
- La meilleure répartition **dépend du budget**. Avec 1 s de simulation, un seul chemin par option est le meilleur choix du différentiel pour les dérivées, et l'un des meilleurs pour le prix. Avec 10 s, **1 000 chemins bien contrôlés sur moins d'options** passent devant, pour les deux réseaux.
- Avec ces labels précis, les deux réseaux se valent sur le prix. Le différentiel garde l'avantage sur la plupart des dérivées, mais pas sur Delta, où le réseau « prix seul » est meilleur.

![Erreur selon la répartition du budget](study.png)

## Résultats

### À budget égal

Erreur sur 2 000 options de test, 10 s de simulation, moyenne sur 3 graines. Prix moyen : 17,5 €, strike 100. Les deux réseaux ont le même temps de simulation et d'entraînement : celui qui n'apprend que le prix voit donc plus de chemins et fait 2,4 fois plus de mises à jour. Chacun a droit à 4 essais de réglage par ligne ; la ligne sans contrôle reprend les réglages de la suivante.

| Contrôle | Chemins par option | Prix : prix seul | Prix : différentiel | 8 dérivées : prix seul | 8 dérivées : différentiel |
|---|---|---|---|---|---|
| aucun | 1 | 0,127 € | **0,040 €** | 22,7 % | **7,1 %** |
| gratuit | 1 | 0,065 € | **0,023 €** | 13,6 % | **4,4 %** |
| gratuit | 10 | 0,034 € | **0,017 €** | 8,2 % | **2,7 %** |
| gratuit | 100 | 0,024 € | **0,014 €** | 5,6 % | **2,8 %** |
| gratuit | 1 000 | **0,028 €** | 0,031 € | **7,1 %** | 11,4 % |
| gratuit | 10 000 | 0,033 € | **0,031 €** | 8,6 % | **6,6 %** |
| exact | 1 | **0,067 €** | 0,092 € | **15,1 %** | 27,7 % |
| exact | 10 | **0,029 €** | 0,031 € | **7,6 %** | 9,2 % |
| exact | 100 | 0,013 € | 0,013 € | 3,6 % | **3,1 %** |
| exact | 1 000 | 0,009 € | **0,008 €** | 2,8 % | **2,1 %** |
| exact | 10 000 | 0,010 € | **0,008 €** | 3,2 % | **2,2 %** |

Les dérivées sont en erreur relative à leur amplitude. Le contrôle « gratuit » utilise le payoff géométrique sachant la variance ; le contrôle « exact » utilise le prix géométrique calculé par Fourier, plus précis mais plus coûteux.

Avec 1 s de simulation :

| Contrôle | Chemins par option | Prix : prix seul | Prix : différentiel | 8 dérivées : prix seul | 8 dérivées : différentiel |
|---|---|---|---|---|---|
| gratuit | 1 | 0,073 € | **0,027 €** | 14,4 % | **4,7 %** |
| gratuit | 10 | 0,059 € | **0,033 €** | 13,3 % | **8,6 %** |
| gratuit | 100 | 0,107 € | **0,069 €** | **20,3 %** | 32,8 % |
| gratuit | 1 000 | 0,089 € | **0,081 €** | **18,2 %** | 25,9 % |
| gratuit | 10 000 | 0,090 € | **0,050 €** | 19,7 % | **11,6 %** |
| exact | 1 | 0,240 € | **0,162 €** | 36,6 % | **25,0 %** |
| exact | 10 | **0,093 €** | 0,102 € | 16,9 % | **15,6 %** |
| exact | 100 | **0,044 €** | 0,054 € | **9,0 %** | 14,9 % |
| exact | 1 000 | 0,030 € | **0,028 €** | 8,2 % | **7,1 %** |
| exact | 10 000 | 0,046 € | **0,023 €** | 10,9 % | **6,0 %** |

Un seul chemin par option (0,027 €) y fait jeu égal avec 1 000 chemins contrôlés (0,028 €) sur le prix pour le différentiel, et donne ses meilleures dérivées. Seule la répartition à 10 000 chemins fait mieux sur le prix (0,023 €).

Le différentiel ne gagne pas partout. À 10 s, avec le contrôle gratuit et 1 000 chemins, ou le contrôle exact et un seul chemin, il fait moins bien. Avec un seul chemin, le contrôle exact coûte bien plus cher que le chemin lui-même : le budget ne paie que 189 205 options, contre 67 661 768 avec le contrôle gratuit.

### Réseaux finaux

100 s de simulation, 1 000 chemins par option, contrôle exact, moyenne sur 3 graines :

| Erreur sur le test | Prix seul | Différentiel |
|---|---|---|
| Prix | 0,0046 € | 0,0050 € |
| Prix, Feller respectée | 0,0042 € | 0,0043 € |
| Prix, Feller violée | 0,0054 € | 0,0063 € |
| Delta | 0,0009 | 0,0013 |
| R² de Gamma (jamais appris) | 0,994 | 0,994 |
| Dérivée en v0 | 1,5 % | 0,9 % |
| Dérivée en κ | 2,5 % | 1,9 % |
| Dérivée en θ | 0,9 % | 1,0 % |
| Dérivée en ξ | 3,0 % | 2,4 % |
| Dérivée en ρ | 2,8 % | 2,5 % |

![Sensibilités selon le spot](sensitivities.png)

### Face au Monte Carlo et à Fourier

Le concurrent est un Monte Carlo avec variable de contrôle exacte. On cherche le nombre de chemins qui lui donne la précision du réseau, puis on mesure les temps, transferts compris.

| | Réseau | Monte Carlo équivalent | Rapport | Amorti à partir de |
|---|---|---|---|---|
| Prix | 0,047 µs | 3 675 µs (87 219 chemins) | ×78 000 | 141 000 options |
| Prix + 8 dérivées | 0,101 µs | 24 661 µs (176 374 chemins) | ×244 000 | 21 000 options |

![Précision et vitesse](benchmark.png)

À lire avec ces précisions :

- Le réseau mesuré est la première graine du différentiel. Son erreur de prix (0,0040 €) est la meilleure des trois ; la moyenne est de 0,0050 €. Avec les deux autres graines, le rapport tombe à 59 000 et 29 000 pour le prix, et à 124 000 et 96 000 avec les dérivées (temps Monte Carlo supposé proportionnel au nombre de chemins).
- Pour la seconde ligne, le Monte Carlo doit égaler le réseau sur les 9 quantités. C'est la dérivée en ρ, la plus bruitée, qui fixe le nombre de chemins : il est alors plus précis que le réseau sur les autres.
- L'amortissement compte la génération des données et l'entraînement. En ajoutant les 40 essais de réglage de ce réseau, il passe à 1 234 000 et 184 000 options.
- Les budgets ne comptent pas le jeu de validation, commun aux deux réseaux : 1 000 options à 100 000 chemins, soit environ 14 s de calcul. C'est plus que les budgets de 1 s et 10 s eux-mêmes. L'amortissement ne compte ni ce jeu, ni la grille à 3 graines, ni les réglages de l'autre réseau.
- Les points à 200 000 chemins et le temps du Monte Carlo avec dérivées ont été mesurés après l'étude, avec le même test et les mêmes graines.
- La borne inférieure par Fourier (Fusai et Kyriakou) se trompe de 0,0077 € sur le prix, un peu plus que le réseau, mais elle est plus précise sur Delta (0,0004). Elle prend 452 µs par option et ne demande aucun entraînement : face à elle, le réseau n'est amorti qu'à partir de 1 100 000 options.

## Deux difficultés rencontrées

**Le schéma d'Euler donne le bon prix mais de mauvaises dérivées.** Quand la variance touche zéro, la dérivée de sa racine explose. Dans un cas où la condition de Feller est violée, la dérivée en v0 estimée par lots de 100 000 chemins a un écart-type de 12,1 avec Euler, contre 0,17 avec le schéma QE d'Andersen, pour une valeur de 28,7. QE réduit fortement le problème sans le supprimer partout (voir les limites).

![Euler contre QE](schemes.png)

**Un pic de gradient pouvait tuer l'entraînement en silence.** Dans une première version de l'étude, certaines graines échouaient nettement. En rejouant l'une d'elles, on voit la norme du gradient bondir à 1 548, contre 0,2 d'ordinaire, puis la sortie du réseau rester bloquée à zéro. La sauvegarde du meilleur réseau masquait la panne. La norme est maintenant bornée, un test le vérifie, et toute l'étude a été refaite.

## Le modèle

Call asiatique arithmétique à 50 dates, sous Heston. Le prix étant homogène en S et K, 8 entrées suffisent :

| Entrée | Domaine |
|---|---|
| ln(S/K) | −0,5 à 0,5 |
| Maturité T | 0,1 à 2 ans |
| Taux r | 1 % à 5 % |
| Variances v0 et θ | 0,01 à 0,25 |
| Retour à la moyenne κ | 0,5 à 5 |
| Volatilité de la variance ξ | 0,1 à 1 |
| Corrélation ρ | −0,9 à 0 |

La condition de Feller est violée pour 31 % des options de test ; elles sont gardées.

Le réseau a 3 couches de 256 neurones (134 145 paramètres) et une sortie toujours positive. Ses dérivées viennent de la différentiation automatique, donc prix et sensibilités sont cohérents.

## Limites

- Paramètres tirés uniformément, sans calibration sur des données de marché. Hors du domaine ci-dessus, le réseau n'a aucune garantie.
- Strike, nombre de dates et type de payoff fixés à l'entraînement (le strike se ramène à 100 par homogénéité).
- Quand la condition de Feller est très violée, les dérivées par chemin restent très bruitées, même avec QE. Avec κ = 0,5, θ = 0,01 et ξ = 1, la dérivée en v0 estimée par lots de 100 000 chemins varie de 27 à 60, pour une valeur d'environ 50. Les erreurs standard des dérivées y sont peu fiables.
- Un seul pas de simulation par date. Avec 4 pas, l'écart de prix reste dans le bruit de la mesure, soit environ 0,004 € : un biais de cet ordre, proche de l'erreur des meilleurs réseaux, n'est pas exclu. Réseau et Monte Carlo partagent ce schéma.
- Temps mesurés sur une seule machine. L'étude complète a tourné sur des cartes de 24 Go ; elle peut manquer de mémoire sur plus petit.

## Reproduire

```bash
git clone https://github.com/Fabichon/deep-pricing-heston.git
cd deep-pricing-heston
pip install -r requirements.txt
pytest                    # tests
python study.py --quick   # version réduite, résultats dans quick_results/
python study.py           # étude complète, environ 2 h sur deux RTX 3090
```

| Fichier | Rôle |
|---|---|
| `heston.py` | Simulation (schéma QE avec correction de martingale) |
| `fourier.py` | Prix géométrique exact et borne inférieure |
| `monte_carlo.py` | Labels par chemin, prix et sensibilités avec variables de contrôle |
| `model.py` | Réseau et entraînement |
| `study.py` | Étude complète |
| `benchmark.py`, `plots.py` | Comparaisons et graphiques |
| `Deep_Pricing_Heston.ipynb` | Présentation pas à pas |
| `results_summary.json` | Résultats de l'étude |

## Références

- B. Huge et A. Savine, *Differential Machine Learning*, 2020.
- L. Andersen, *Simple and efficient simulation of the Heston stochastic volatility model*, Journal of Computational Finance, 2008.
- B. Kim et I.-S. Wee, *Pricing of geometric Asian options under Heston's stochastic volatility model*, Quantitative Finance, 2014.
- G. Fusai et I. Kyriakou, *General optimized lower and upper bounds for discrete and continuous arithmetic Asian options*, Mathematics of Operations Research, 2016.
