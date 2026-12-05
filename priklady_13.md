# Papírové příklady — Cvičení 13

Naivní Bayesův klasifikátor: Bayesovo pravidlo na diagnostickém testu, odhad
parametrů gaussovského modelu z malé tabulky, vybavení přes logaritmy,
podtečení a trik log-sum-exp, důsledek porušení naivního předpokladu
a vyhodnocení proti baseline. Příklady používají **stejnou notaci a stejné
výpočty** jako `src/likelihood.py`, `src/gaussian_nb.py`, `src/baseline.py`
a `src/metrics.py`. Hodnoty jsou zvoleny tak, aby výpočet bylo možné provést
ručně (s kalkulačkou pro logaritmy).

**Řešení nejsou součástí repozitáře.** Výsledky si ověřte u vyučujícího nebo
výpočtem svými funkcemi ze `src/`, jakmile je doplníte (ukázka je na konci
souboru).

Značení je stejné jako v kódu:

- Vzorky jsou řádky matice `x` (tvar $(n, d)$), třídy $c \in$ `classes_`.
- Apriorní pravděpodobnost $P(c) = n_c / n$ (`class_prior_`).
- Parametry třídy: střední hodnota $\mu_{c,f}$ (`theta_`) a rozptyl
  $\sigma^2_{c,f}$ (`var_`) každého příznaku $f$; rozptyl je **vychýlený**
  odhad (dělí se $n_c$, jako `np.var`).
- Log-hustota jednoho příznaku:
  $\log p(x_f \mid c) = -\tfrac12\left(\log(2\pi\sigma^2_{c,f}) + \dfrac{(x_f-\mu_{c,f})^2}{\sigma^2_{c,f}}\right)$.
- Naivní předpoklad: $\log p(\mathbf{x}\mid c) = \sum_f \log p(x_f \mid c)$ (`log_prob`).
- Sdružený logaritmus (`predict_joint_log_proba`):
  $\mathrm{jll}_c(\mathbf{x}) = \log P(c) + \log p(\mathbf{x}\mid c)$.
- Predikce (`predict`): $\hat c = \arg\max_c \mathrm{jll}_c(\mathbf{x})$.
- Aposteriorní pravděpodobnost (`predict_proba`):
  $P(c\mid\mathbf{x}) = \dfrac{e^{\mathrm{jll}_c - m}}{\sum_j e^{\mathrm{jll}_j - m}}$, kde $m = \max_j \mathrm{jll}_j$.
- Matice záměn (`confusion_matrix`): řádky = skutečné třídy, sloupce = predikované.

---

## Příklad 1 — Bayesovo pravidlo: pozitivní screeningový test

Onemocnění má v populaci prevalenci 1 %. Screeningový test má senzitivitu
90 % ($P(+\mid \text{nemoc}) = 0{,}90$) a specificitu 95 %
($P(-\mid \text{zdravý}) = 0{,}95$).

**Úkoly:**

a) Určete apriorní pravděpodobnosti obou tříd (nemoc, zdravý) a věrohodnosti
   $P(+\mid \text{nemoc})$, $P(+\mid \text{zdravý})$.

b) Spočítejte $P(\text{nemoc}\mid +)$. Vysvětlete, proč je hodnota nízká,
   přestože má test senzitivitu 90 %.

c) Spočítejte $P(\text{nemoc}\mid -)$.

d) Jak by se odpověď b) změnila, kdyby se test prováděl jen u pacientů
   s příznaky, mezi nimiž je prevalence 20 %? (Postačí kvalitativní odpověď; výpočet je rozšiřující.)

e) Který člen Bayesova pravidla v naivním Bayesově klasifikátoru odpovídá
   prevalenci a který přesnosti testu?

---

## Příklad 2 — Trénink: odhad parametrů z tabulky

Trénovací data mají dva příznaky a dvě třídy:

| vzorek | $x_1$ | $x_2$ | třída |
|---|---|---|---|
| 1 | 1 | 2 | A |
| 2 | 3 | 2 | A |
| 3 | 3 | 4 | A |
| 4 | 5 | 4 | A |
| 5 | 6 | 1 | B |
| 6 | 8 | 5 | B |

`var_smoothing` je nulový (k rozptylům se nepřičítá žádná konstanta).

**Úkoly:**

a) Spočítejte apriorní pravděpodobnosti $P(A)$ a $P(B)$.

b) Pro každou třídu a každý příznak spočítejte $\mu_{c,f}$ a $\sigma^2_{c,f}$
   (vychýlený odhad). Výsledek zapište jako matice `theta_` a `var_` tvaru $(2, 2)$.

c) Kolik parametrů celkem se model naučil? Kolik by jich měl model
   s **plnou** kovarianční maticí každé třídy (jako QDA)? Obecně pro $k$ tříd
   a $d$ příznaků?

d) Kdyby třída B obsahovala jen vzorek 5, jaký by byl $\sigma^2_{B,f}$? Jaký by
   byl důsledek pro výpočet log-hustoty a jakou roli proto má `var_smoothing`?

---

## Příklad 3 — Vybavení přes logaritmy

Použijte parametry z příkladu 2 a klasifikujte bod $\mathbf{x} = (5,\ 3)$.

**Úkoly:**

a) Pro třídu A spočítejte zvlášť $\log p(x_1\mid A)$ a $\log p(x_2\mid A)$,
   pak $\mathrm{jll}_A(\mathbf{x})$. Totéž pro třídu B.

b) Kterou třídu model predikuje?

c) Ukažte, že rozdíl $\mathrm{jll}_A - \mathrm{jll}_B$ lze zapsat přesně
   jako $a + b\ln 2$ s racionálními $a, b$ (pomůcka: $\log\frac{2/3}{1/3}$,
   $\log 4\pi - \log 2\pi$ …).

d) Spočítejte $P(A\mid\mathbf{x})$ a $P(B\mid\mathbf{x})$.

e) Příznak $x_2$ má v obou třídách stejnou střední hodnotu. Přispívá přesto
   k rozhodnutí? Kterým směrem a proč?

---

## Příklad 4 — Podtečení a trik log-sum-exp

**Úkoly:**

a) Vzorek má 30 příznaků a hustota každého z nich v dané třídě je
   $p(x_f\mid c) = 10^{-12}$. Spočítejte součin všech 30 hustot. Lze toto číslo
   uložit ve `float64` (nejmenší kladné normalizované číslo je přibližně
   $2{,}2\cdot 10^{-308}$, nejmenší subnormální $4{,}9\cdot 10^{-324}$)?

b) Spočítejte totéž v logaritmu, $\sum_f \log p(x_f\mid c)$.

c) Model vrátil pro vzorek $\mathrm{jll} = (-1000,\ -1002)$. Co vyjde, když
   pravděpodobnosti spočítáte přímo jako $e^{\mathrm{jll}_c} / \sum_j e^{\mathrm{jll}_j}$?

d) Spočítejte $P(c\mid\mathbf{x})$ trikem log-sum-exp (odečtení maxima).
   Proč odečtení konstanty výsledek nezmění?

---

## Příklad 5 — Vliv zdvojeného příznaku

Binární úloha, $P(A) = P(B) = 0{,}5$. Jediný příznak $x_1$ má v bodě
$\mathbf{x}$ poměr věrohodností $p(x_1\mid A) / p(x_1\mid B) = 3$.

**Úkoly:**

a) Spočítejte $P(A\mid\mathbf{x})$.

b) Data se omylem rozšíří o kopii příznaku, $x_2 = x_1$ (dokonalá korelace).
   Jakou hodnotu $P(A\mid\mathbf{x})$ spočítá naivní Bayes? Jakou při třech
   kopiích?

c) Změní se predikovaná třída? Změní se kalibrace pravděpodobností?
   Vysvětlete na tomto příkladu, proč naivní Bayes často volí správnou třídu,
   zatímco jeho $P(c\mid\mathbf{x})$ bývá soustavně příliš blízko 0 nebo 1.

d) Na datech breast cancer je řada příznaků silně korelovaná (poloměr,
   obvod a plocha jádra). Které modely ze srovnání ve fázi B3 nezávislost
   příznaků nepředpokládají?

---

## Příklad 6 — Matice záměn a baseline

Naivní Bayes vytvořil na testovacích datech breast cancer (171 vzorků) matici
záměn (řádky = skutečnost, sloupce = predikce):

|               | pred. maligní | pred. benigní |
|---|---|---|
| **maligní**   | 57 | 7 |
| **benigní**   | 2 | 105 |

**Úkoly:**

a) Spočítejte accuracy.

b) Spočítejte accuracy baseline, která vždy predikuje většinovou třídu.
   Kterou třídu baseline predikuje (trénovací data mají stejný poměr tříd jako
   testovací)?

c) Spočítejte senzitivitu (maligní = pozitivní třída) a specificitu.
   Jakou senzitivitu má baseline?

d) Model překonal baseline o více než 0,30 v accuracy. Je tento rozdíl
   dostatečným argumentem pro použití modelu v klinickém screeningu? Která
   z obou chyb má v této úloze závažnější důsledky?

e) Jak lze posunout rozhodnutí naivního Bayese ve prospěch vyšší
   senzitivity bez nového tréninku modelu? (Pomůcka: místo
   $\arg\max$ použijte práh na $P(\text{maligní}\mid\mathbf{x})$.)

---

## Ověření vlastním kódem

Jakmile doplníte úkoly v `src/`, můžete výsledky příkladů 2 a 3 ověřit:

```python
from functools import partial

import numpy as np

from src import GaussianNB, make_likelihood

x = np.array([[1, 2], [3, 2], [3, 4], [5, 4], [6, 1], [8, 5]], dtype=float)
y = np.array(["A", "A", "A", "A", "B", "B"])

model = GaussianNB(partial(make_likelihood, "gaussian"), var_smoothing=0.0).fit(x, y)
print(model.class_prior_, model.theta_, model.var_, sep="\n")

bod = np.array([[5.0, 3.0]])
print(model.predict_joint_log_proba(bod), model.predict_proba(bod), model.predict(bod))
```
