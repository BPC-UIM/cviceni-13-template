# Cvičení 13: Naivní Bayesův klasifikátor

Třinácté praktické cvičení předmětu **Umělá inteligence v medicíně** uzavírá
blok modelů učení s učitelem (Cvičení 08 neuron, Cvičení 09–10 vícevrstvá síť
a její učení, Cvičení 11 regrese v PyTorch, Cvičení 12 SVM)
**pravděpodobnostním klasifikátorem**.
Naivní Bayesův klasifikátor (*Naive Bayes Classifier*, NBC) nehledá hranici
tříd optimalizací, ale modeluje, jak data jednotlivých tříd vznikají:
odhaduje apriorní pravděpodobnost každé třídy a rozdělení příznaků uvnitř
třídy. Klasifikace je pak přímou aplikací Bayesovy věty.

Student implementuje celý model v NumPy: **gaussovskou strategii
třídně podmíněného rozdělení** $p(\mathbf{x}\mid c)$ s tovární funkcí,
**trénink** (odhad parametrů uzavřenými vzorci), **vybavení** (inferenci,
tj. predikci třídy nového vzorku) přes sdružený logaritmus, **aposteriorní pravděpodobnosti** trikem log-sum-exp a **uložení
modelu** do `.npz`. Dále implementuje **klasifikátor většinové třídy**
(baseline) a metriky **accuracy** a **matici záměn** pro libovolný počet tříd.

Cvičení má dvě části. **Část A** pracuje se dvěma příznaky datové sady Iris
(tři třídy kosatců); ve dvou rozměrech lze zobrazit naučené Gaussovy křivky,
elipsy rozptylu, mapu aposteriorních pravděpodobností a 3D graf sdružené
hustoty. **Část B** vyhodnocuje model na datové sadě **Breast Cancer
Wisconsin** (569 nádorů, 30 příznaků, třídy 0 = maligní, 1 = benigní)
a srovnává ho s baseline a s diskriminativními modely SVM a MLP ze
`scikit-learn`. Na rozdíl od Cvičení 09–12 se zde nepoužívá žádná iterační
optimalizace: trénink je jeden průchod daty.

---

## Obsah

1. [Cíle cvičení](#cíle-cvičení)
2. [Struktura repozitáře](#struktura-repozitáře)
3. [Instalace a spuštění](#instalace-a-spuštění)
4. [Teoretický základ](#teoretický-základ)
5. [Konfigurace projektu](#konfigurace-projektu)
6. [Pokyny k vypracování](#pokyny-k-vypracování)
7. [Lokální testování](#lokální-testování)
8. [Doplňkové (papírové) příklady](#doplňkové-papírové-příklady)
9. [Odevzdání](#odevzdání)

---

## Cíle cvičení

Po dokončení tohoto cvičení student:

1. **Odvodí Bayesovu větu a Bayesovo rozhodovací pravidlo** z definice
   podmíněné pravděpodobnosti a vysvětlí, proč volba třídy s nejvyšší
   aposteriorní pravděpodobností minimalizuje pravděpodobnost chybné
   klasifikace.
2. **Rozumí roli apriorní pravděpodobnosti** — posunu rozhodovací hranice
   při nevyvážených třídách a nízké pozitivní prediktivní hodnotě testu při
   nízké prevalenci.
3. **Vysvětlí naivní předpoklad podmíněné nezávislosti** — jeho přínos
   (lineární počet parametrů v počtu příznaků), geometrický význam
   (diagonální kovarianční matice, elipsy rovnoběžné s osami) a důsledky
   jeho porušení pro kalibraci pravděpodobností.
4. **Implementuje trénink bez iterační optimalizace** — odhadne $P(c)$,
   $\mu_{c,f}$ a $\sigma^2_{c,f}$ metodou maximální věrohodnosti vektorovými
   operacemi NumPy.
5. **Provádí výpočet v logaritmech** — zdůvodní ho podtečením v aritmetice
   `float64` a implementuje stabilní normalizaci trikem log-sum-exp.
6. **Vyhodnotí model proti baseline** — spočítá accuracy a matici záměn
   a posoudí, zda model triviální baseline překonává o předem zvolený rozdíl.
7. **Rozliší generativní a diskriminativní model** — interpretuje rozdíl
   přesnosti naivního Bayese, SVM a MLP a jeho příčiny.
8. **Uplatní vzory Strategy, Factory a dependency injection** — tvar
   rozdělení $p(\mathbf{x}\mid c)$ je vyměnitelná strategie a model dostává
   továrnu strategií zvenku, stejný vzor jako jádra v Cvičení 12.
9. **Uloží a načte model** — naučené parametry zapíše do `.npz` a obnoví
   model bez nového tréninku, stejně jako u induktivních modelů od
   Cvičení 05.

---

## Struktura repozitáře

```
cviceni-13-template/
├── cviceni_13.py              # Hlavní pipeline, fáze A1–B3 (PŘEDVYPLNĚNO)
├── config.yaml                # Konfigurace experimentu (YAML)
├── test_cviceni_13.py         # Automatické testy (pytest)
├── priklady_13.md             # Papírové příklady, BEZ řešení
├── requirements.txt           # Python závislosti (zamčené verze)
├── .gitignore
├── .github/workflows/tests.yml  # Testy na GitHubu po každém push
├── src/
│   ├── __init__.py            # Re-exporty balíčku (neupravujte)
│   ├── base.py                # BaseClassifier: fit / predict / score (předvyplněno)
│   ├── likelihood.py          # LikelihoodStrategy (předvyplněno); GaussianLikelihood a make_likelihood — ÚKOL
│   ├── gaussian_nb.py         # GaussianNB — ÚKOL: fit, vybavení, save/load; konstruktor předvyplněn
│   ├── baseline.py            # MajorityClassBaseline — ÚKOL
│   └── metrics.py             # accuracy, confusion_matrix — ÚKOL
├── dataio/
│   ├── __init__.py            # Re-exporty balíčku (neupravujte)
│   ├── config_manager.py      # Dataclassy + load_config + validate_config (předvyplněno)
│   ├── loaders.py             # Iris 2D, Breast Cancer, stratifikované rozdělení (předvyplněno)
│   └── plotting.py            # Histogramy, mapa P(c | x), 3D graf, matice záměn, srovnání (předvyplněno)
├── utils/
│   ├── __init__.py            # Re-exporty balíčku (neupravujte)
│   ├── reporting.py           # Hlášky pipeline [NENI HOTOVO], [CHYBA ...], [PRESKOCENO], [OK]
│   ├── containers.py          # Přepravky výsledků mezi fázemi (SplitData, SklearnAgreement, ComparisonRow)
│   ├── adapter.py             # SklearnClassifier: adapter modelů sklearn na BaseClassifier
│   └── experiment.py          # build_nbc, compare_with_sklearn, compare_models, ...
├── docs/
│   ├── img/                   # Obrázky k tomuto README
│   └── code/gen_figures.py    # Skript, kterým byly obrázky v docs/img/ vytvořeny
├── graphs/                    # Výstupní grafy (generuje pipeline)
│   └── .gitkeep
└── models/                    # Uložený model models/nbc_iris.npz (generuje pipeline)
    └── .gitkeep
```

> **Poznámka k souborům `__init__.py`:** Každá složka s Python kódem
> obsahuje `__init__.py`, který ji označuje jako balíček a definuje veřejné
> API. Díky tomu lze psát `from src import GaussianNB` místo
> `from src.gaussian_nb import GaussianNB`. **Tyto soubory neupravujte.**

> **Tři balíčky, tři role.** `src/` obsahuje látku cvičení (studentské
> úkoly), `dataio/` načítá data a konfiguraci a vykresluje grafy, `utils/`
> řídí běh pipeline. Závislosti vedou jedním směrem: `utils` → `src`,
> `dataio`. Balíčky `dataio/` a `utils/` jsou **předvyplněné celé**;
> `NotImplementedError` se v nich nevyskytuje.

> **Jazyk kódu.** Identifikátory (třídy, funkce, proměnné, testy) jsou
> anglicky, dokumentační řetězce, komentáře a hlášky pipeline česky. Názvy
> atributů a metod modelu odpovídají `sklearn.naive_bayes.GaussianNB`
> (`class_prior_`, `theta_`, `var_`, `predict_joint_log_proba`), aby bylo
> možné vlastní implementaci přímo porovnat s knihovní.

> **Data se nestahují.** Obě datové sady jsou součástí `scikit-learn`.
> Příznaky se nestandardizují: naivní Bayes odhaduje střední hodnotu
> a rozptyl každého příznaku zvlášť, a jeho výsledek proto na měřítku
> příznaků nezávisí. Standardizaci potřebují až SVM a MLP ve fázi B3; provádí
> ji adapter `SklearnClassifier`.

---

## Instalace a spuštění

### 1. Vytvoření virtuálního prostředí

```bash
python -m venv .venv
```

Aktivace (Windows):
```bash
.venv\Scripts\activate
```

Aktivace (Linux / macOS):
```bash
source .venv/bin/activate
```

### 2. Instalace závislostí

```bash
pip install -r requirements.txt
```

Cvičení používá `numpy` (model), `scipy` (referenční hustoty v testech),
`scikit-learn` (datové sady, referenční `GaussianNB`, SVM a MLP ke srovnání),
`matplotlib` (grafy), `pyyaml` (konfigurace) a `pytest` (testy). Verze jsou
v `requirements.txt` zamčené. Knihovna PyTorch se nepoužívá.

### 3. Spuštění

```bash
python cviceni_13.py
```

Pipeline je rozdělena do sedmi fází a **každá fáze má vlastní ošetření
chyb**. Fáze, která narazí na nedokončený úkol, vypíše hlášku
`[NENI HOTOVO] Ukol: …` a pipeline pokračuje další fází. Fáze, jejíž vstup
z předchozí fáze není k dispozici, vypíše `[PRESKOCENO]`. Jiná výjimka
z vašeho kódu (nesplněný `assert`, chybný tvar pole) se vypíše jako
`[CHYBA IMPLEMENTACE]` s typem chyby. Kontroly proti `scikit-learn` končí
značkou `[OK]` nebo `[CHYBA]`. Ve stavu kostry proto pipeline nikdy
nekončí nezpracovaným tracebackem; fáze A1 a srovnání SVM s MLP ve fázi B3
proběhnou i bez dokončených úkolů.

| Fáze | Funkce | Data | Obsah | Výstup v `graphs/` |
|:---|:---|:---|:---|:---|
| A1 | `phase_a1_data` | Iris 2D | Rozdělení dat, histogramy příznaků po třídách | `a1_histogramy.png` |
| A2 | `phase_a2_training` | Iris 2D | Trénink, tabulka $P(c)$, $\mu$, $\sigma$, kontrola proti `sklearn` | `a2_histogramy_gauss.png` |
| A3 | `phase_a3_inference` | Iris 2D | $P(c\mid\mathbf{x})$, mapa s elipsami, 3D graf, accuracy, matice záměn | `a3_aposteriorni_mapa.png`, `a3_krajina_3d.png`, `a3_matice_zamen.png` |
| A4 | `phase_a4_save_load` | Iris 2D | Uložení do `models/nbc_iris.npz` a kontrolní načtení | — |
| B1 | `phase_b1_breast_cancer` | Breast Cancer | Model na 30 příznacích, kontrola proti `sklearn`, podtečení, matice záměn | `b1_matice_zamen.png` |
| B2 | `phase_b2_baseline` | Breast Cancer | Baseline většinové třídy a kontrola rozdílu accuracy | — |
| B3 | `phase_b3_comparison` | Breast Cancer | Srovnání baseline, naivního Bayese, SVM a MLP jednou smyčkou | `b3_srovnani_modelu.png` |

> **Jediná výjimka — načtení konfigurace.** `load_config()` volá
> `validate_config()`; obsahuje-li `config.yaml` neplatnou hodnotu, pipeline
> se ukončí hláškou `[CHYBA KONFIGURACE]` hned na začátku. Obě funkce jsou
> předvyplněné, takže při nezměněné konfiguraci tento stav nenastane.

Jednotlivé metody lze mezitím ověřovat přes `pytest`, viz
[Lokální testování](#lokální-testování).

---

## Teoretický základ

### 1. Bayesova věta a Bayesův klasifikátor

Klasifikační úloha se v pravděpodobnostním pojetí formuluje takto: vzorek je
popsán vektorem příznaků $\mathbf{x} = (x_1, \dots, x_d)$, jeho třída je
náhodná veličina $Y$ s hodnotami $c \in \{c_1, \dots, c_k\}$. Úplný popis
dat poskytuje **sdružené rozdělení** $p(\mathbf{x}, c)$: udává, jak často se
vyskytuje vzorek $\mathbf{x}$ společně se třídou $c$. Klasifikátor má pro
pozorované $\mathbf{x}$ určit třídu, tedy pracovat s **podmíněnou
pravděpodobností** $P(c\mid\mathbf{x})$.

#### 1.1 Odvození Bayesovy věty

Podmíněná pravděpodobnost jevu $A$ za podmínky $B$ je definována jako

$$
P(A\mid B) = \frac{P(A \cap B)}{P(B)}, \qquad P(B) > 0.
$$

Z definice plyne **pravidlo součinu**, které lze zapsat dvěma způsoby podle
toho, který jev je podmínkou:

$$
P(A \cap B) = P(B)\,P(A\mid B) = P(A)\,P(B\mid A).
$$

Pro třídu $c$ a vektor příznaků $\mathbf{x}$ dává pravidlo součinu dva
rozklady téhož sdruženého rozdělení:

$$
p(\mathbf{x}, c) = P(c)\,p(\mathbf{x}\mid c) = p(\mathbf{x})\,P(c\mid\mathbf{x}).
$$

Porovnáním obou pravých stran a vydělením $p(\mathbf{x})$ vzniká
**Bayesova věta**:

$$
P(c\mid\mathbf{x}) = \frac{P(c)\,p(\mathbf{x}\mid c)}{p(\mathbf{x})}.
$$

Pro spojité příznaky se pravděpodobnosti jevů $\{\mathbf{X} = \mathbf{x}\}$
nahrazují hustotami $p(\cdot)$. Vztah platí ve stejném tvaru: uvažuje-li se
malé okolí bodu $\mathbf{x}$ o objemu $\Delta$, je
$P(\mathbf{X} \in \text{okolí}) \approx p(\mathbf{x})\,\Delta$ a objem
$\Delta$ se v čitateli i jmenovateli zkrátí.

Význam věty spočívá v tom, že vyjadřuje obtížně odhadnutelnou veličinu
$P(c\mid\mathbf{x})$ pomocí veličin, které lze odhadnout z trénovacích dat
po jednotlivých třídách:

| Člen | Název | Význam | V kódu |
|:---|:---|:---|:---|
| $P(c)$ | apriorní pravděpodobnost | pravděpodobnost třídy před pozorováním $\mathbf{x}$ (prevalence) | `class_prior_` |
| $p(\mathbf{x}\mid c)$ | věrohodnost (*likelihood*), třídně podmíněná hustota | hustota příznaků uvnitř třídy $c$ | `LikelihoodStrategy.log_prob` |
| $p(\mathbf{x})$ | evidence, marginální hustota | normalizační konstanta, stejná pro všechny třídy | `predict_proba` (normalizace) |
| $P(c\mid\mathbf{x})$ | aposteriorní pravděpodobnost | pravděpodobnost třídy po pozorování $\mathbf{x}$ | `predict_proba` |

#### 1.2 Evidence a zákon celkové pravděpodobnosti

Jmenovatel $p(\mathbf{x})$ se nemusí odhadovat samostatně. Třídy tvoří
rozklad prostoru jevů (každý vzorek patří právě do jedné třídy), a podle
**zákona celkové pravděpodobnosti** proto platí

$$
p(\mathbf{x}) = \sum_{j=1}^{k} p(\mathbf{x}, c_j) = \sum_{j=1}^{k} P(c_j)\,p(\mathbf{x}\mid c_j).
$$

Evidence je tedy součet čitatelů Bayesovy věty přes všechny třídy. Odtud
plyne, že aposteriorní pravděpodobnosti jsou čitatelé normalizované na
součet 1:

$$
P(c\mid\mathbf{x}) = \frac{P(c)\,p(\mathbf{x}\mid c)}{\sum_{j=1}^{k} P(c_j)\,p(\mathbf{x}\mid c_j)},
\qquad \sum_{c} P(c\mid\mathbf{x}) = 1.
$$

Tento vztah implementuje metoda `predict_proba` (v logaritmech, viz
kapitolu 6).

#### 1.3 Bayesovo rozhodovací pravidlo a jeho optimalita

Klasifikátor je funkce $g$, která vzorku $\mathbf{x}$ přiřadí třídu
$g(\mathbf{x})$. Je-li vzorek $\mathbf{x}$ zařazen do třídy $g(\mathbf{x})$,
je klasifikace chybná s podmíněnou pravděpodobností

$$
P(\text{chyba}\mid\mathbf{x}) = 1 - P\big(g(\mathbf{x})\mid\mathbf{x}\big).
$$

Celková pravděpodobnost chyby je střední hodnota přes všechny vzorky:

$$
P(\text{chyba}) = \int \Big(1 - P\big(g(\mathbf{x})\mid\mathbf{x}\big)\Big)\,p(\mathbf{x})\,d\mathbf{x}.
$$

Hustota $p(\mathbf{x})$ je nezáporná, integrál je proto minimální, je-li
integrand minimální v každém bodě zvlášť. To nastává, když $g$ v každém
bodě volí třídu s nejvyšší aposteriorní pravděpodobností:

$$
\hat c(\mathbf{x}) = \arg\max_c P(c\mid\mathbf{x}) = \arg\max_c P(c)\,p(\mathbf{x}\mid c).
$$

Druhá rovnost platí, protože $p(\mathbf{x})$ na třídě nezávisí a kladná
konstanta nemění polohu maxima. Pro **výběr** třídy tedy evidenci počítat
není třeba. Pravidlo se nazývá **Bayesovo rozhodovací pravidlo** nebo
pravidlo MAP (*maximum a posteriori*) a klasifikátor, který ho používá se
skutečnými rozděleními, **Bayesův klasifikátor**. Jeho pravděpodobnost
chyby (**Bayesova chyba**) je dolní mezí chyby libovolného klasifikátoru,
který pracuje s týmiž příznaky.

Skutečná rozdělení $P(c)$ a $p(\mathbf{x}\mid c)$ ovšem nejsou známa.
**Generativní klasifikátor** je proto odhadne z trénovacích dat a odhady
dosadí do pravidla MAP. Naivní Bayesův klasifikátor je takový klasifikátor
s jednou konkrétní volbou modelu $p(\mathbf{x}\mid c)$ (kapitoly 2 a 3).
Optimalita pravidla se na něj přenáší jen v té míře, v jaké jsou odhady
rozdělení správné.

> **Přesah:** Pravidlo MAP minimalizuje počet chyb a všechny chyby
> považuje za stejně závažné. V medicíně je přehlédnutí maligního nádoru
> (falešně negativní výsledek, cena $\lambda_\mathrm{FN}$) obvykle závažnější
> než zbytečné došetření (falešně pozitivní výsledek, cena
> $\lambda_\mathrm{FP}$). Minimalizace **střední ceny** vede ke stejnému
> postupu, jen s jiným prahem: třída „maligní“ se volí, platí-li
> $P(\text{maligní}\mid\mathbf{x}) > \lambda_\mathrm{FP} / (\lambda_\mathrm{FP} + \lambda_\mathrm{FN})$.
> Pravidlo MAP odpovídá $\lambda_\mathrm{FP} = \lambda_\mathrm{FN}$, tedy
> prahu 0,5. Proto je u diagnostických modelů podstatné mít k dispozici
> pravděpodobnosti, nikoli pouze predikované třídy.

#### 1.4 Vliv apriorní pravděpodobnosti

![Bayesovo pravidlo v 1D a vliv apriorní pravděpodobnosti](docs/img/bayes_1d_prior.png)

Obrázek zobrazuje dvě třídy se stejným rozptylem a jeden příznak. Horní
řádek zobrazuje čitatele Bayesovy věty $P(c)\,p(x\mid c)$ (plnou čarou)
a samotné věrohodnosti $p(x\mid c)$ (tečkovaně), dolní řádek aposteriorní
pravděpodobnosti, jejichž součet je v každém bodě roven 1. Hranice tříd leží
v průsečíku čitatelů, kde $P(A\mid x) = P(B\mid x) = 0{,}5$. Při stejných
apriorních pravděpodobnostech (vlevo) leží hranice uprostřed mezi středními
hodnotami. Je-li třída A čtyřikrát častější (vpravo), věrohodnosti se
nemění, čitatel třídy B se však zmenší a hranice se posune směrem k méně
časté třídě B. Model pak přiřazuje třídě A i vzorky, které by při stejných
apriorních pravděpodobnostech zařadil do třídy B.

Stejný mechanismus určuje pozitivní prediktivní hodnotu (PPV) diagnostického
testu. Se senzitivitou $\mathrm{Se} = P(+\mid\text{nemoc})$, specificitou
$\mathrm{Sp} = P(-\mid\text{zdravý})$ a prevalencí $\pi = P(\text{nemoc})$
dává Bayesova věta

$$
P(\text{nemoc}\mid +) = \frac{\mathrm{Se}\cdot\pi}{\mathrm{Se}\cdot\pi + (1-\mathrm{Sp})\,(1-\pi)}.
$$

Při nízké prevalenci je člen $(1-\mathrm{Sp})(1-\pi)$ ve jmenovateli
velký i pro přesný test a pozitivní prediktivní hodnota je nízká; s rostoucí
prevalencí roste (papírový příklad 1).

![Screening 1000 osob: prevalence 2 %](docs/img/base_rate_screening.png)

Obrázek ukazuje 1000 vyšetřených osob při prevalenci 2 %, senzitivitě 95 %
a specificitě 90 %. Nemocných je 20 a test z nich správně označí 19,
současně však označí jako pozitivních 10 % z 980 zdravých osob, tedy 98.
Mezi 117 pozitivními výsledky tak převažují zdravé osoby: nízká apriorní
pravděpodobnost onemocnění převáží vysokou věrohodnost pozitivního výsledku.

---

### 2. Naivní předpoklad podmíněné nezávislosti

Odhad obecného $d$-rozměrného rozdělení $p(\mathbf{x}\mid c)$ vyžaduje
s rostoucím $d$ velké množství dat. Naivní Bayesův klasifikátor proto
předpokládá, že příznaky jsou **v rámci každé třídy** navzájem nezávislé:

$$
p(\mathbf{x}\mid c) = \prod_{f=1}^{d} p(x_f\mid c).
$$

Místo jednoho $d$-rozměrného rozdělení se odhaduje $d$ jednorozměrných.
Pro gaussovský model to znamená $2d$ parametrů na třídu místo
$d + d(d+1)/2$ parametrů vícerozměrného normálního rozdělení s plnou
kovarianční maticí. Pro 30 příznaků datové sady Breast Cancer jde o 60
parametrů místo 495.

Předpoklad je na reálných datech téměř vždy porušen; například poloměr,
obvod a plocha buněčného jádra jsou silně korelované. Klasifikátor přesto
často volí správnou třídu, protože pravidlo MAP závisí jen na **pořadí**
tříd podle $P(c)\,p(\mathbf{x}\mid c)$, nikoli na přesných hodnotách
pravděpodobností.

> **Upozornění:** Porušení nezávislosti se projevuje především na
> **aposteriorních pravděpodobnostech**. Informace obsažená v korelovaných
> příznacích se započítá vícekrát, a hodnoty $P(c\mid\mathbf{x})$ jsou proto
> soustavně příliš blízko 0 nebo 1 (papírový příklad 5). Model může mít
> vysokou accuracy a současně špatnou kalibraci pravděpodobností.

---

### 3. Gaussovský naivní Bayes

Pro spojité příznaky se každé $p(x_f\mid c)$ modeluje normálním rozdělením
s vlastní střední hodnotou a rozptylem:

$$
p(x_f\mid c) = \frac{1}{\sqrt{2\pi\sigma^2_{c,f}}}
\exp\!\left(-\frac{(x_f-\mu_{c,f})^2}{2\sigma^2_{c,f}}\right).
$$

Součin jednorozměrných normálních hustot je vícerozměrná normální hustota
s **diagonální** kovarianční maticí
$\Sigma_c = \operatorname{diag}(\sigma^2_{c,1}, \dots, \sigma^2_{c,d})$.
Její vrstevnice jsou elipsy (v obecné dimenzi elipsoidy), jejichž osy jsou
**rovnoběžné s osami souřadnic**.

![Naivní (diagonální) vs. plná kovariance](docs/img/naivni_vs_plna_kov.png)

Délka a šířka okvětního lístku třídy versicolor jsou silně korelované
(korelační koeficient 0,79) a body tvoří šikmo orientovaný mrak. Model
naivního Bayese (vlevo) obsahuje pouze rozptyly jednotlivých příznaků;
jeho elipsy jsou proto rovnoběžné s osami, zasahují do oblastí bez dat
(vlevo nahoře a vpravo dole) a část bodů na koncích mraku leží vně elipsy
2σ. Model s plnou kovarianční maticí (vpravo) odhaduje navíc kovarianci
a osy jeho elips sledují orientaci dat. Tentýž jev zobrazuje graf
`a3_aposteriorni_mapa.png`, který vytváří pipeline.

> **Přesah:** Modely s jedním normálním rozdělením na třídu se liší tvarem
> kovarianční matice. **Naivní Bayes** používá diagonální matici pro každou
> třídu, **kvadratická diskriminační analýza** (QDA) plnou matici pro každou
> třídu a **lineární diskriminační analýza** (LDA) jednu plnou matici
> společnou všem třídám, takže její hranice jsou lineární. Model směsi
> normálních rozdělení (*Gaussian Mixture Model*, GMM) rozšiřuje tento přístup
> jiným směrem: rozdělení třídy popisuje váženým součtem několika normálních
> složek, jejichž parametry se odhadují iteračně algoritmem EM.

> **Přesah: dekorelace příznaků metodou PCA.** PCA z Cvičení 05
> diagonalizuje kovarianční matici **všech** dat dohromady. Ta se skládá
> z kovariance uvnitř tříd a z rozptylu středních hodnot tříd. Naivní
> předpoklad se však týká kovariance **uvnitř každé třídy**. Rotace do
> hlavních komponent proto korelaci uvnitř tříd obecně neodstraní: na
> příznacích okvětního lístku kosatců klesne korelace třídy versicolor
> z 0,79 na −0,23, korelace třídy virginica se ale změní z 0,32 na −0,32.
> Jedna rotace diagonalizuje kovarianci všech tříd současně jen tehdy,
> mají-li všechny třídy stejnou kovarianční matici a rotace se počítá
> z kovariance uvnitř tříd; pro různé kovarianční matice by každá třída
> potřebovala vlastní rotaci, což odpovídá modelu QDA. Nekorelovanost navíc
> znamená nezávislost pouze pro normální rozdělení. Na datové sadě Breast
> Cancer (stejné rozdělení dat jako ve fázi B1) snižuje standardizace
> a PCA průměrnou absolutní korelaci uvnitř tříd z 0,33 na 0,09, accuracy
> naivního Bayese však klesne přibližně o 9 procentních bodů, protože rozdělení hlavních
> komponent uvnitř tříd se od normálního rozdělení odchyluje více než
> rozdělení původních příznaků.

---

### 4. Trénink: odhad parametrů metodou maximální věrohodnosti

Trénink neobsahuje iterační smyčku. Parametry, které maximalizují
věrohodnost trénovacích dat, mají pro normální rozdělení uzavřený tvar
a počítají se přímo ze vzorků každé třídy:

$$
P(c) = \frac{n_c}{n},\qquad
\mu_{c,f} = \frac{1}{n_c}\sum_{i:\,y_i = c} x_{i,f},\qquad
\sigma^2_{c,f} = \frac{1}{n_c}\sum_{i:\,y_i = c} (x_{i,f}-\mu_{c,f})^2 + \varepsilon,
$$

kde $n_c$ je počet trénovacích vzorků třídy $c$ a $n$ počet všech
trénovacích vzorků. Odhad rozptylu metodou maximální věrohodnosti je
**vychýlený** (dělí se $n_c$, nikoli $n_c - 1$). Odpovídá výchozímu chování
`np.var` i odhadu, který používá `sklearn.naive_bayes.GaussianNB`.

Konstanta $\varepsilon$ zabraňuje nulovému rozptylu, který nastane, mají-li
všechny vzorky třídy v daném příznaku stejnou hodnotu; nulový rozptyl by
vedl k výrazu $\log 0$ a k dělení nulou. Stejně jako v `scikit-learn` se
$\varepsilon$ volí relativně k měřítku dat:

$$
\varepsilon = \mathrm{var\_smoothing}\cdot\max_f \operatorname{var}(x_f),
$$

kde rozptyly se počítají přes **všechna** trénovací data (metoda
`_var_floor`, předvyplněno).

---

### 5. Vybavení (inference) v logaritmech

Součin desítek hustot je velmi malé číslo. Na datech Breast Cancer klesá
$\log P(c) + \log p(\mathbf{x}\mid c)$ u vzorků vzdálených od středu třídy
na stovky až tisíce záporných jednotek (nejmenší hodnotu vypíše fáze B1),
zatímco nejmenší kladné číslo v aritmetice `float64` je řádově
$10^{-308}$, tj. $e^{-708}$. Hustota $e^{\mathrm{jll}}$ s menším exponentem se
proto zaokrouhlí na nulu (**podtečení**, *underflow*).
Logaritmus je rostoucí funkce, zachovává polohu maxima a převádí součin na
součet:

$$
\mathrm{jll}_c(\mathbf{x}) = \log P(c) + \sum_{f=1}^{d} \log p(x_f\mid c),
\qquad
\log p(x_f\mid c) = -\frac12\left(\log(2\pi\sigma^2_{c,f}) + \frac{(x_f-\mu_{c,f})^2}{\sigma^2_{c,f}}\right).
$$

Veličinu $\mathrm{jll}$ (*joint log likelihood*, sdružený logaritmus) vrací
metoda `predict_joint_log_proba`. Predikce je
$\hat c = \arg\max_c \mathrm{jll}_c$.

| Operace | V pravděpodobnostech | V logaritmech |
|:---|:---|:---|
| naivní předpoklad | $\prod_f p(x_f\mid c)$ | $\sum_f \log p(x_f\mid c)$ |
| čitatel Bayesovy věty | $P(c)\cdot p(\mathbf{x}\mid c)$ | $\log P(c) + \log p(\mathbf{x}\mid c)$ |
| výběr třídy | $\arg\max$ | $\arg\max$ (stejný výsledek) |
| rozsah hodnot | velmi malá čísla, pod $\approx 10^{-308}$ podtečou na 0 | běžná záporná i kladná čísla, bez podtečení |

#### 5.1 Průchod jedním vzorkem

Vybavení nového vzorku $\mathbf{x}$ probíhá v těchto krocích. Obrázky
ukazují model naučený na všech 150 kosatcích a smyšlený nový květ.

1. **Výšky Gaussových křivek.** Pro každou třídu $c$ a každý příznak $f$ se
   naučená normální hustota vyhodnotí v hodnotě $x_f$; výsledkem je výška
   křivky $p(x_f\mid c)$ v místě vzorku. Jde o hustotu, nikoli
   pravděpodobnost, a může být větší než 1.

   ![Krok 1: výšky Gaussových křivek v hodnotách příznaků](docs/img/vybaveni_1_hustoty.png)

2. **Naivní předpoklad.** Výšky jednotlivých příznaků se vynásobí, v kódu
   se sečtou jejich logaritmy (`log_prob`). Ve dvou rozměrech je součin
   $p(x_1\mid c)\,p(x_2\mid c)$ výškou „kopce“ třídy $c$ v bodě
   $\mathbf{x}$; vrstevnice kopce jsou elipsy rovnoběžné s osami.

   ![Krok 2: součin hustot jako výška 2D kopce třídy](docs/img/vybaveni_2_kopce.png)

3. **Apriorní pravděpodobnost.** K součtu se přičte $\log P(c)$; vznikne
   $\mathrm{jll}_c(\mathbf{x})$, jeden sloupec matice z
   `predict_joint_log_proba`.
4. **Rozhodnutí.** `predict` vybere třídu s největším $\mathrm{jll}_c$
   (pravidlo MAP z kapitoly 1.3); evidenci k tomu počítat netřeba.
5. **Pravděpodobnosti.** `predict_proba` převede $\mathrm{jll}$ na
   $P(c\mid\mathbf{x})$ normalizací přes všechny třídy (kapitola 6).

![Kroky 3–5: součet logaritmů, argmax a normalizace](docs/img/vybaveni_3_vypocet.png)

Jednotlivé příznaky mohou svědčit pro různé třídy; o výsledku rozhoduje až
součet logaritmů přes všechny příznaky.

---

### 6. Aposteriorní pravděpodobnosti: log-sum-exp

Aposteriorní pravděpodobnosti vznikají normalizací čitatelů (kapitola 1.2):

$$
P(c\mid\mathbf{x}) = \frac{e^{\mathrm{jll}_c}}{\sum_j e^{\mathrm{jll}_j}}.
$$

Přímý výpočet selže, jsou-li všechny hodnoty $\mathrm{jll}_j$ velmi záporné
(menší než přibližně $-745$): čitatel i jmenovatel podtečou na nulu
a výsledek je $0/0$. Řešením je odečíst před umocněním řádkové maximum
$m = \max_j \mathrm{jll}_j$:

$$
P(c\mid\mathbf{x}) = \frac{e^{\mathrm{jll}_c - m}}{\sum_j e^{\mathrm{jll}_j - m}}.
$$

Čitatel i jmenovatel se vynásobí stejným činitelem $e^{-m}$, hodnota zlomku
se tedy nemění. Největší exponent je nyní roven nule, jmenovatel je alespoň
1 a podtéct nemůže. Stejnou úpravu používají numerické knihovny při výpočtu
funkce softmax.

---

### 7. Geometrie hranic tříd a 3D graf

Graf `a3_krajina_3d.png` zobrazuje nad rovinou dvou příznaků **horní
obálku** čitatelů Bayesovy věty, $\max_c P(c)\,p(\mathbf{x}\mid c)$,
obarvenou třídou, která v daném bodě maxima dosahuje. Plocha každé třídy má
jediné maximum v bodě $\boldsymbol\mu_c$. Hranice tříd leží tam, kde se
plochy dvou tříd protínají a kde se mění barva obálky.

- **Lineární panel** zobrazuje vliv rozptylu: třída setosa má malé rozptyly,
  a proto úzké a vysoké maximum, neboť integrál hustoty je vždy roven jedné.
- **Logaritmický panel** zobrazuje $\max_c \mathrm{jll}_c$. Logaritmus
  normální hustoty je kvadratická funkce, plochy jednotlivých tříd jsou
  proto konkávní paraboloidy. Hranice mezi třídami $A$ a $B$ je množina bodů,
  kde $\mathrm{jll}_A = \mathrm{jll}_B$. Rozdíl dvou kvadratických funkcí je
  kvadratická funkce, hranice gaussovského naivního Bayese jsou tedy
  **kuželosečky** (v grafu `a3_aposteriorni_mapa.png` oblouky elips
  a hyperbol). Mají-li obě třídy stejné rozptyly, kvadratické členy se
  odečtou a hranice je přímka.

---

### 8. Generativní a diskriminativní model

| | Generativní (naivní Bayes) | Diskriminativní (SVM, MLP) |
|:---|:---|:---|
| Co se modeluje | $P(c)$ a $p(\mathbf{x}\mid c)$, tedy rozdělení dat každé třídy | přímo hranice tříd nebo $P(c\mid\mathbf{x})$ |
| Trénink | jeden průchod daty, uzavřené vzorce | iterační optimalizace |
| Předpoklady | tvar rozdělení, nezávislost příznaků uvnitř třídy | žádný předpoklad o rozdělení $\mathbf{x}$ |
| Škálování příznaků | není potřeba (každý příznak má vlastní $\mu$ a $\sigma^2$) | nutné |
| Malý počet trénovacích dat | málo parametrů, stabilní odhad | více parametrů, vyšší riziko přeučení |
| Přesnost při porušených předpokladech | nižší | obvykle vyšší |

Výhoda generativního modelu při malém počtu trénovacích dat je obecná
tendence, nikoli pravidlo: závisí na tom, jak dobře data splňují předpoklady
modelu, a na konkrétní úloze se nemusí projevit. Fáze B3 porovná na datech
Breast Cancer baseline, naivního Bayese, SVM a MLP. Diskriminativní modely
bývají přesnější, vyžadují však iterační trénink, standardizaci příznaků
a volbu hyperparametrů ($C$, $\gamma$, architektura sítě).

---

### 9. Baseline

Baseline určuje accuracy modelu, který příznaky nevyužívá. Klasifikátor
většinové třídy predikuje pro každý vzorek nejčastější třídu trénovacích
dat. Na nevyvážených datech dosahuje vysoké accuracy, rovné podílu
většinové třídy, přestože
nemá žádnou diagnostickou hodnotu: jeho senzitivita pro maligní nádory je
nulová.

> **Poznámka:** Hodnotu accuracy nelze interpretovat bez srovnání
> s baseline. Accuracy 0,65 je na vyvážených datech se dvěma třídami
> výrazně nad úrovní náhodného zařazení, na datech Breast Cancer však
> odpovídá modelu, který příznaky nevyužívá. Pipeline proto ve fázi B2
> vypisuje obě hodnoty a porovnává jejich rozdíl s prahem
> `diagnostics.baseline_margin`.

---

### 10. Matice záměn

Matice záměn $C$ obsahuje v buňce $C_{ij}$ počet vzorků skutečné třídy $i$
predikovaných jako třída $j$ (konvence `sklearn.metrics.confusion_matrix`).
Diagonála obsahuje správně zařazené vzorky. Pro dvě třídy s pozitivní
třídou na druhém místě má matice tvar
$\begin{pmatrix}\mathrm{TN} & \mathrm{FP}\\ \mathrm{FN} & \mathrm{TP}\end{pmatrix}$
jako v Cvičení 06.

> **Pozor na pořadí tříd v části B.** V datové sadě Breast Cancer je
> pozitivní třída (maligní) třídou 0, tedy na **prvním** místě. Matice
> záměn ve fázi B1 (a v papírovém příkladu 6) má proto tvar
> $\begin{pmatrix}\mathrm{TP} & \mathrm{FN}\\ \mathrm{FP} & \mathrm{TN}\end{pmatrix}$:
> senzitivita je $C_{00} / (C_{00} + C_{01})$, specificita
> $C_{11} / (C_{10} + C_{11})$. Význam buňky vždy určuje pořadí tříd
> v `labels`, nikoli její poloha v matici.

Funkce `confusion_matrix` v tomto cvičení pracuje s **libovolným počtem
tříd a libovolnými značkami** (čísla $0, \dots, k-1$, hodnoty $\pm 1$
i řetězce). Řádky a sloupce se indexují **pozicí** třídy v seznamu
`labels`, nikoli hodnotou třídy.

---

### 11. Architektura kódu

```mermaid
classDiagram
    class BaseClassifier {
        <<abstract>>
        +fit(x, y)
        +predict(x)
        +score(x, y)
    }
    class LikelihoodStrategy {
        <<abstract>>
        +fit(xc, var_floor)
        +log_prob(x)
    }
    BaseClassifier <|-- GaussianNB
    BaseClassifier <|-- MajorityClassBaseline
    BaseClassifier <|-- SklearnClassifier
    LikelihoodStrategy <|-- GaussianLikelihood
    GaussianNB o-- LikelihoodStrategy : jedna na třídu
```

*Textová záloha:* `GaussianNB`, `MajorityClassBaseline` a `SklearnClassifier`
dědí od `BaseClassifier`. `GaussianNB` obsahuje jednu instanci
`LikelihoodStrategy` pro každou třídu; jedinou implementací strategie je
`GaussianLikelihood`.

- **Šablona rozhraní** `BaseClassifier` — všechny modely mají metody `fit`
  a `predict` a společnou metodu `score`. Srovnání ve fázi B3 je proto
  jediná smyčka přes slovník modelů (`compare_models`).
- **Strategy + Factory** — tvar rozdělení $p(\mathbf{x}\mid c)$ je
  vyměnitelná strategie, kterou vytváří tovární funkce `make_likelihood`
  podle jména z `config.yaml`. Registr obsahuje jen `gaussian`; strategii
  pro binární příznaky (Bernoulliho rozdělení) by bylo možné přidat bez
  změny třídy `GaussianNB`.
- **Dependency injection** — `GaussianNB` strategii nevytváří podle jména
  sám, ale dostává v konstruktoru **továrnu** `likelihood_factory`, tedy
  funkci bez argumentů, která při každém volání vrátí novou instanci
  strategie. Pipeline továrnu sestavuje ve funkci `build_nbc` jako
  `functools.partial(make_likelihood, "gaussian")`. Testy stejným způsobem
  předávají vlastní referenční strategii a ověřují `GaussianNB` nezávisle na
  implementaci `GaussianLikelihood`.
- **Adapter** — `utils.SklearnClassifier` obaluje odhadovač `scikit-learn`
  včetně standardizace příznaků tak, aby měl rozhraní `BaseClassifier`.

---

### 12. Uložení modelu

Naučený naivní Bayes je tvořen několika poli: třídami, apriorními
pravděpodobnostmi a parametry strategie každé třídy. Ukládá se proto do
formátu `.npz` funkcí `np.savez`, nikdy pomocí modulu `pickle`: soubor
obsahuje jen pojmenovaná číselná a textová pole a lze ho načíst
s parametrem `allow_pickle=False`. Jméno strategie se ukládá jako řetězec
a při načtení se strategie znovu vytvoří tovární funkcí `make_likelihood`.
Stav strategie zpřístupňují předvyplněné metody `state_dict`
a `load_state_dict`.

| Klíč v `.npz` | Obsah | Tvar (Iris) |
|:---|:---|:---|
| `classes` | `classes_` | `(3,)` |
| `prior` | `class_prior_` | `(3,)` |
| `smoothing` | `var_smoothing` | `()` |
| `likelihood` | jméno strategie | `()` |
| `lik_mu_`, `lik_var_` | `mu_`, `var_` všech tříd pod sebou | `(3, 2)` |

---

### 13. Rozdělení implementace mezi studenta a knihovny

| Komponenta | Kdo počítá | Poznámka |
|:---|:---|:---|
| Odhad $\mu_{c,f}$, $\sigma^2_{c,f}$, log-hustota (`GaussianLikelihood`) | **student** | jádro modelu |
| Registr strategií (`make_likelihood`) | **student** | vzor Factory |
| Trénink, sdružený logaritmus, predikce, log-sum-exp (`GaussianNB`) | **student** | jádro cvičení |
| Uložení a načtení modelu (`.npz`) | **student** | model jako uložené parametry |
| Baseline, accuracy, matice záměn | **student** | vyhodnocení |
| `BaseClassifier`, `LikelihoodStrategy`, konstruktor `GaussianNB`, `_var_floor` | **předvyplněno** (`src/`) | rozhraní a pomocné metody |
| Referenční `GaussianNB`, SVM, MLP, standardizace | `scikit-learn` | orákulum a srovnání |
| Data, konfigurace, grafy, orchestrace pipeline | **předvyplněno** (`dataio/`, `utils/`) | není předmětem cvičení |

---

## Konfigurace projektu

### Soubor `config.yaml`

```yaml
paths:
  graphs_dir: graphs          # vystupni grafy (.png)
  models_dir: models          # ulozene modely (.npz)

data:
  test_size: 0.3              # podil testovacich vzorku (stratifikace)
  iris_features:              # presne DVA priznaky kosatcu pro cast A
    - petal length (cm)
    - petal width (cm)

nbc:
  likelihood: gaussian        # strategie p(x | c) pro make_likelihood
  var_smoothing: 1.0e-9       # epsilon = var_smoothing * max rozptyl priznaku

compare:                      # modely ze scikit-learn pro fazi B3
  svm_c: 1.0
  mlp_hidden: [32]
  mlp_max_iter: 1000

diagnostics:
  sklearn_tolerance: 1.0e-8   # max |vlastni - sklearn|
  load_tolerance: 1.0e-12     # max |P(c|x) puvodniho - nacteneho modelu|
  baseline_margin: 0.05       # minimalni rozdil accuracy modelu a baseline

seed: 42
```

Změna příznaků kosatců, podílu testovacích dat nebo parametru
`var_smoothing` je úprava konfigurace, nikoli kódu. Například dvojice
`sepal length (cm)` a `sepal width (cm)` vede k výraznému překryvu tříd
versicolor a virginica.

### Typovaná konfigurace (dataclassy)

Konfigurace se načítá funkcí `load_config()` a vrací jako instance
dataclassy `ExperimentConfig`. Struktura dataclass zrcadlí sekce YAML:

```
ExperimentConfig
├── paths:       PathsConfig        (graphs_dir, models_dir)
├── data:        DataConfig         (test_size, iris_features)
├── nbc:         NBCConfig          (likelihood, var_smoothing)
├── compare:     CompareConfig      (svm_c, mlp_hidden, mlp_max_iter)
├── diagnostics: DiagnosticsConfig  (sklearn_tolerance, load_tolerance, baseline_margin)
└── seed:        int
```

K hodnotám se přistupuje **přes atributy, nikoli přes klíče slovníku**:

```python
# Místo:   cfg["nbc"]["var_smoothing"]   ← chyba až za běhu při překlepu
# Správně: cfg.nbc.var_smoothing         ← editor odhalí překlep okamžitě
```

`validate_config()` ověří rozsahy hodnot (`0 < test_size < 1`, právě dva
různé příznaky kosatců, známé jméno strategie, `var_smoothing >= 0`, …)
a při porušení vyvolá `ValueError` s hláškou, která uvádí klíč včetně
sekce, například
`nbc.likelihood musi byt jedno z gaussian, zadano: 'bernoulli'`.

---

## Pokyny k vypracování

Otevřete soubory `src/likelihood.py`, `src/gaussian_nb.py`,
`src/baseline.py` a `src/metrics.py` a nahraďte všechny výskyty
`raise NotImplementedError("Ukol: …")` funkčním kódem. Doporučené pořadí
je pořadí bloků:

- **Bloky I–IV** na sobě v pipeline závisejí (strategie → tovární funkce →
  trénink → vybavení); fáze A2 a B1 proběhnou až po dokončení bloků I–III.
- **Bloky V–VII** lze doplnit v libovolném pořadí. Fáze A3 však vedle
  bloku IV potřebuje i metriky z bloku VII, fáze A4 blok V a fáze B2
  baseline z bloku VI.
- **Testy** jsou na pořadí nezávislé: testy třídy `GaussianNB` používají
  vlastní referenční strategii (viz [Lokální testování](#lokální-testování)),
  takže je lze splnit i před dokončením bloku I.

Komentáře ve tvaru `# assert  Ověřte, že …` jsou **nápovědy pro validaci
vstupů**. Napište na daná místa odpovídající příkazy `assert`; chrání před
obtížně dohledatelnými chybami při chybném vstupu. Všechny výpočty
provádějte **vektorově v NumPy**: smyčka přes třídy je přípustná, smyčka
přes vzorky nikoli (s výjimkou funkce `confusion_matrix`).

> **Předpoklad z předchozích cvičení: žádný.** Do tohoto cvičení se
> nekopíruje žádný kód. Návaznost je koncepční: rozhraní `fit`/`predict`
> z cvičení se `scikit-learn`, baseline z Cvičení 11, vzor Strategy +
> Factory z Cvičení 03 a 12, ukládání modelu z Cvičení 05.

---

### Blok I: Strategie `GaussianLikelihood` — `src/likelihood.py`

Abstraktní třída `LikelihoodStrategy` je **předvyplněná** včetně metod
`state_dict` a `load_state_dict`. Jedna instance strategie popisuje
rozdělení **jedné** třídy.

> **Časté chyby v tomto bloku:**
> - **Nevychýlený rozptyl.** `np.var(..., ddof=1)` dělí $n_c - 1$; testy
>   i `scikit-learn` očekávají vychýlený odhad (výchozí `ddof=0`).
> - **Chybějící `var_floor`.** Konstanta se přičítá ke **všem** rozptylům,
>   nejen k nulovým.
> - **Součet přes nesprávnou osu.** Log-hustoty příznaků se sčítají přes
>   `axis=1`; výsledek má tvar `(m,)`, jedna hodnota na vzorek.
> - **Výpočet hustoty místo logaritmu.** Výraz `np.log(np.exp(...))`
>   podtéká stejně jako součin hustot; logaritmus se počítá přímo
>   z výrazu v exponentu.

#### `GaussianLikelihood.fit(xc, var_floor)`

```
# Vstup:  xc tvaru (n_c, d) — vzorky JEDNÉ třídy; var_floor — konstanta epsilon
# Výstup: self
#
# 1. Ověřte (assert), že xc je matice a třída má alespoň jeden vzorek.
# 2. self.mu_  = průměr každého sloupce xc                     (tvar (d,))
# 3. self.var_ = vychýlený rozptyl každého sloupce + var_floor (tvar (d,))
# 4. Vraťte self.
```

#### `GaussianLikelihood.log_prob(x)`

```
# Vstup:  x tvaru (m, d)
# Výstup: log p(x | c) tvaru (m,)
#
# 1. Ověřte (assert), že strategie je naučená a x má d sloupců.
# 2. Matice (m, d):  -1/2 * ( log(2 pi var_) + (x - mu_)^2 / var_ )
#    (mu_ a var_ se k řádkům přičtou broadcastingem).
# 3. Sečtěte přes příznaky (axis=1). Součet odpovídá naivnímu předpokladu.
```

### Blok II: Tovární funkce `make_likelihood` — `src/likelihood.py`

```
# Vstup:  name — jméno strategie z config.yaml
# Výstup: NOVÁ instance strategie
#
# 1. Sestavte registr: slovník jméno -> třída, {"gaussian": GaussianLikelihood}.
# 2. Není-li jméno v registru, vyvolejte ValueError se seznamem povolených jmen.
# 3. Vraťte novou instanci zvolené třídy (každé volání vrací jiný objekt).
```

---

### Blok III: Trénink `GaussianNB.fit` — `src/gaussian_nb.py`

Konstruktor, metoda `_var_floor` a vlastnosti `theta_` a `var_` jsou
**předvyplněné**.

> **Časté chyby v tomto bloku:**
> - **Jedna strategie pro všechny třídy.** Továrna `self.likelihood_factory`
>   se volá **pro každou třídu zvlášť**; opakované použití jedné instance
>   přepíše parametry předchozí třídy.
> - **Apriorní pravděpodobnosti jako seznam.** `class_prior_` musí být
>   `np.ndarray` tvaru `(k,)`.
> - **`var_floor` z dat jedné třídy.** Metoda `_var_floor` se volá jednou
>   na **všech** trénovacích datech.

#### `fit(x, y)`

```
# 1. Ověřte (assert) tvary x (n, d) a y (n,).
# 2. self.classes_ = seřazené unikátní třídy (np.unique).
# 3. var_floor = self._var_floor(x)            (předvyplněno)
# 4. Pro každou třídu c v pořadí classes_:
#    a) vzorky třídy maskou x[y == c],
#    b) apriorní pravděpodobnost = jejich počet / počet všech vzorků,
#    c) strategie = self.likelihood_factory(); naučte ji fit(xc, var_floor).
# 5. Uložte self.class_prior_ (np.ndarray (k,)) a self.likelihoods_ (seznam délky k).
# 6. Vraťte self.
```

### Blok IV: Vybavení — `src/gaussian_nb.py`

> **Časté chyby v tomto bloku:**
> - **Index místo třídy.** `np.argmax` vrací pozici sloupce; třída se
>   získá jako `self.classes_[index]`. Rozdíl se projeví u tříd, které
>   nejsou $0, \dots, k-1$ (testy používají i textové třídy).
> - **Log-sum-exp bez odečtení maxima.** Výsledek je správný na datech
>   kosatců, ale daleko od dat vrací `nan` (kapitola 6).
> - **Maximum přes celou matici.** Maximum se odečítá po řádcích
>   (`axis=1, keepdims=True`), nikoli jedno maximum celé matice.

#### `predict_joint_log_proba(x)`

```
# 1. Ověřte (assert), že model je natrénovaný a x je matice.
# 2. Matice jll (m, k); sloupec i = log(class_prior_[i]) + likelihoods_[i].log_prob(x).
```

#### `predict(x)`

```
# 1. Index maxima v každém řádku jll (np.argmax, axis=1) převeďte na třídu
#    přes self.classes_.
```

#### `predict_proba(x)`

```
# 1. jll = self.predict_joint_log_proba(x)
# 2. Od každého řádku odečtěte jeho maximum (keepdims=True).
# 3. Aplikujte np.exp a vydělte součtem řádku; každý řádek má součet 1.
```

### Blok V: Uložení a načtení — `src/gaussian_nb.py`

> **Časté chyby v tomto bloku:**
> - **Pole místo řetězce a čísla.** `np.load` vrací každý klíč jako pole
>   NumPy, i skalár: `data["likelihood"]` je 0rozměrné pole, nikoli `str`.
>   Volání `make_likelihood(data["likelihood"])` skončí chybou
>   `TypeError: unhashable type`. Jméno strategie převeďte funkcí `str(...)`,
>   `var_smoothing` funkcí `float(...)`.
> - **Neuzavřený soubor.** `np.load` u `.npz` otevře soubor a ponechá ho
>   otevřený; ve Windows pak nelze soubor přepsat ani smazat. Používejte
>   `with np.load(path, allow_pickle=False) as data:` a všechna pole
>   přečtěte uvnitř bloku `with`.
> - **Objektová pole.** Ukládá-li se seznam strategií nebo slovník přímo,
>   `np.savez` vytvoří objektové pole, které nelze načíst s
>   `allow_pickle=False`. Ukládejte jen čísla a řetězce (jméno strategie,
>   parametry poskládané `np.stack`).
> - **Jedna strategie pro všechny třídy.** Továrna se volá pro každou třídu
>   zvlášť, stejně jako ve `fit`.

#### `save(path)`

```
# 1. Ověřte (assert), že model je natrénovaný a path končí na .npz.
# 2. np.savez s klíči classes, prior, smoothing, likelihood (jméno strategie)
#    a lik_<key> pro každý klíč ze state_keys strategie (np.stack přes třídy).
#
# Pipeline volá save() s cestou "models/nbc_iris.npz".
```

#### `load(path)` — `@classmethod`

```
# 1. Ověřte (assert), že soubor existuje.
# 2. with np.load(path, allow_pickle=False) as data:   (kroky 3–5 uvnitř bloku)
# 3.   Továrna z uloženého jména:  name = str(data["likelihood"]);
#      factory = lambda: make_likelihood(name).
# 4.   model = cls(factory, float(data["smoothing"])); nastavte classes_
#      a class_prior_.
# 5.   Pro každou třídu i: strategie = factory();
#      strategie.load_state_dict({key: data[f"lik_{key}"][i] for key in state_keys}).
# 6. Vraťte model připravený k predict() bez nového tréninku.
```

---

### Blok VI: Baseline `MajorityClassBaseline` — `src/baseline.py`

```
# fit(x, y):
# 1. Ověřte (assert), že x a y mají stejný počet vzorků.
# 2. np.unique(y, return_counts=True); třídu s nejvyšší četností uložte
#    do self.majority_ (při shodě četností se volí první, tj. nejmenší třída).
# 3. Vraťte self.

# predict(x):
# 1. Ověřte (assert), že model je natrénovaný.
# 2. Vraťte pole délky len(x) vyplněné hodnotou self.majority_ (np.full).
```

### Blok VII: Metriky — `src/metrics.py`

> **Častá chyba v tomto bloku:** indexování matice záměn **hodnotou**
> třídy (`cm[y_true[i], y_pred[i]]`). Pro třídy $\pm 1$ nebo řetězce vede
> k chybě nebo k nesprávnému výsledku; buňka se určuje **pozicí** třídy
> v `labels`.

```
# accuracy(y_true, y_pred):
# 1. Ověřte (assert) stejný tvar a neprázdnost polí.
# 2. Vraťte podíl shod jako Python float.

# confusion_matrix(y_true, y_pred, labels=None):
# 1. Ověřte (assert) stejný tvar polí.
# 2. labels=None → seřazené unikátní třídy z obou polí dohromady.
# 3. Slovník třída -> pozice v labels; nulová matice (k, k) typu int.
# 4. Pro každou dvojici (skutečná, predikovaná) přičtěte 1 do buňky
#    [pozice skutečné, pozice predikované].
```

### Doporučené experimenty (nehodnotí se)

1. V `config.yaml` zvolte jinou dvojici příznaků kosatců (například
   `sepal length (cm)` a `sepal width (cm)`) a porovnejte mapu
   aposteriorních pravděpodobností, 3D graf a accuracy.
2. Nastavte `nbc.var_smoothing` postupně na `1.0e-9`, `1.0e-3`, `0.1`
   a `1.0` a sledujte změnu elips a accuracy na datech Breast Cancer.
3. V grafu `a3_aposteriorni_mapa.png` vyhledejte oblast vzdálenou od všech
   trénovacích dat, kterou model přiřazuje třídě bez vzorků v jejím okolí,
   a vysvětlete příčinu pomocí rozptylů tříd.
4. Porovnejte `predict_proba` naivního Bayese na testovacích datech
   Breast Cancer s `predict_proba` logistické regrese
   (`sklearn.linear_model.LogisticRegression` na standardizovaných datech)
   a určete, který model častěji vrací pravděpodobnosti vyšší než 0,999.

---

## Lokální testování

Spusťte automatické testy příkazem:

```bash
python -m pytest test_cviceni_13.py -v
```

| Třída testů | Co ověřuje |
|:---|:---|
| `TestBaseClassifier` | Abstraktní rozhraní, společné `score` jako podíl shod, dědičnost všech modelů. |
| `TestGaussianLikelihood` | `mu_` a vychýlený `var_` proti NumPy, přičtení `var_floor`, `log_prob` proti `scipy.stats.norm.logpdf` i ručnímu výpočtu, konečné hodnoty daleko od dat, `state_dict`. |
| `TestMakeLikelihood` | Správná třída, nová instance při každém volání, `ValueError` pro neznámé jméno. |
| `TestGaussianNB` | Apriorní pravděpodobnosti, jedna strategie na třídu z injektované továrny, **parametry, `jll` a predikce shodné se `sklearn.naive_bayes.GaussianNB`** na datech Iris i Breast Cancer, `predict_proba` proti `sklearn` a jeho stabilita daleko od dat, textové značky tříd, integrace s `make_likelihood`. |
| `TestSaveLoad` | Předepsané klíče `.npz` bez objektových polí, shodné $P(c\mid\mathbf{x})$ po načtení, textové třídy, chyba pro nesprávnou příponu. |
| `TestMajorityClassBaseline` | Většinová třída, shoda četností, accuracy na datech Breast Cancer. |
| `TestMetrics` | `accuracy` a `confusion_matrix` proti `sklearn.metrics`, značky $\pm 1$ a řetězce, pořadí `labels`, chybějící třída. |
| `TestDataAndConfig` | Načítání dat, stratifikace, načtení `config.yaml`, `ValueError` se jménem klíče pro neplatné hodnoty a soubory. |
| `TestPipelineUtils` | Předvyplněný balíček `utils/`: adapter (standardizace jen z trénovacích dat), předání továrny, srovnávací smyčka po nedokončeném modelu, podtečení, hlášky, všechny grafy. |

Testy třídy `GaussianNB` používají vlastní referenční strategii, kterou
předávají přes továrnu. Jejich výsledek proto **nezávisí** na tom, zda je
dokončena `GaussianLikelihood`.

Dokud nejsou příslušné metody hotové, testy, které je volají, se hlásí jako
**`xfail`** (očekávané selhání na `NotImplementedError`) a celá sada skončí
s návratovým kódem 0; jde o záměrné chování. Jakmile metodu doplníte,
stejný test začne procházet a ve výpisu se zobrazí jako `XPASS`. Hotová
implementace nemá ve výpisu žádný `XFAIL` ani `FAILED`, pouze `PASSED`
a `XPASS`.

Průběžně ověřujte i celou pipeline:

```bash
python cviceni_13.py
```

Hotová implementace nevypíše žádnou hlášku `[NENI HOTOVO]`,
`[CHYBA IMPLEMENTACE]` ani `[CHYBA]` a všechny kontroly končí značkou
`[OK]`.

---

## Doplňkové (papírové) příklady

Soubor [`priklady_13.md`](priklady_13.md) obsahuje šest příkladů k ručnímu
výpočtu:

1. **Bayesova věta na screeningovém testu** — pozitivní prediktivní hodnota
   při nízké a vyšší prevalenci.
2. **Odhad parametrů z malé tabulky** — $P(c)$, $\mu_{c,f}$, vychýlený
   $\sigma^2_{c,f}$.
3. **Vybavení přes logaritmy** — sdružený logaritmus a aposteriorní
   pravděpodobnost pro zadaný bod.
4. **Podtečení a log-sum-exp** — přímý a stabilní výpočet normalizace.
5. **Zdvojený příznak** — vliv porušení nezávislosti na $P(c\mid\mathbf{x})$.
6. **Matice záměn a baseline** — accuracy, senzitivita a specificita
   z matice záměn a srovnání s klasifikátorem většinové třídy.

Příklady 2–4 odpovídají metodám, které programujete v `src/likelihood.py`
a `src/gaussian_nb.py`, a výsledky lze ověřit vlastní implementací.
**Řešení nejsou součástí repozitáře**; výsledky si ověřte u vyučujícího
nebo výpočtem v `numpy`.

---

## Odevzdání

Úloha se odevzdává ve **vaší kopii tohoto repozitáře** (vytvořené tlačítkem
*Use this template*). Po dokončení implementace proveďte:

```bash
git add src/likelihood.py src/gaussian_nb.py src/baseline.py src/metrics.py
git commit -m "Implementace cvičení 13"
git push
```

Po každém `push` se automaticky spustí testy (workflow
`.github/workflows/tests.yml`). Výsledek se zobrazí u commitu (zelená fajfka
nebo červený křížek) a v záložce **Actions**. V nové kopii vytvořené
z template jsou Actions vypnuté; jednorázově je povolte v záložce
**Actions**.

> **Význam výsledku kontroly.** Nedokončené testy se hlásí jako `xfail`,
> výsledek kontroly je proto úspěšný již v nové kopii repozitáře. Úspěšná
> kontrola znamená, že žádný test neselhal, nikoli že je implementace
> úplná; počet položek `XFAIL` ve výpisu kroku `pytest` udává, kolik testů
> zbývá. Neúspěšná kontrola znamená chybu ve vašem kódu (`FAILED`).

> **Soubory, které se neodevzdávají:** `src/__init__.py`, `src/base.py`,
> `dataio/` a `utils/` (celé balíčky), `cviceni_13.py`, `config.yaml`,
> `test_cviceni_13.py`, `requirements.txt`, `docs/` a `.github/` jsou
> předvyplněny a nemají se měnit. `config.yaml` lze pro experimenty upravit
> lokálně, ale neodevzdává se. Obsah složek `graphs/` a `models/` se
> generuje za běhu a do repozitáře nepatří.
