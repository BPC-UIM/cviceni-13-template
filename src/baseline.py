"""Trivialni referencni klasifikator: vzdy predikuje nejcastejsi tridu.

Baseline odpovida na otazku "kolik bych mel spravne, kdybych data vubec
nepouzil?". Je to stejna myslenka jako persistence baseline v cv11 (zitra
bude stejne jako dnes): model ma cenu jen tehdy, kdyz baseline ZNATELNE
prekona. U nevyvazenych dat (napr. 63 % benignich nadoru) ma i model, ktery
"nic neumi", accuracy 0.63 -- samotne cislo accuracy bez baseline proto nic
nerika.
"""

from __future__ import annotations

import numpy as np

from src.base import BaseClassifier


class MajorityClassBaseline(BaseClassifier):
    """Klasifikator vetsinove tridy (UKOL).

    Atributy (po ``fit``)
    ---------------------
    majority_ :
        Nejcastejsi trida trenovacich dat. Pri shode cetnosti vyhrava
        nejmensi trida (chovani ``np.argmax`` nad serazenymi tridami
        z ``np.unique``).
    """

    def __init__(self) -> None:
        """Pripravi prazdny model (PREDVYPLNENO)."""
        self.majority_ = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "MajorityClassBaseline":
        """Zapamatuje si nejcastejsi tridu z ``y`` (UKOL).

        Postup: ``np.unique(y, return_counts=True)`` vrati serazene tridy
        a jejich cetnosti; ulozte tridu s nejvyssi cetnosti do ``self.majority_``.
        Priznaky ``x`` se nepouzivaji (overte jen, ze sedi pocet radku).

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(n, d)`` -- ignoruji se.
        y : np.ndarray
            Tridy, tvar ``(n,)``.

        Navratova hodnota
        -----------------
        MajorityClassBaseline
            ``self``.
        """
        y = np.asarray(y)
        # assert  Ověřte, že x a y mají stejný počet vzorků
        raise NotImplementedError(
            "Ukol: doplnte MajorityClassBaseline.fit -- zapamatujte si nejcastejsi tridu z y."
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Vrati vetsinovou tridu pro kazdy vzorek (UKOL).

        Parametry
        ---------
        x : np.ndarray
            Priznaky, tvar ``(m, d)`` -- pouzije se jen pocet radku.

        Navratova hodnota
        -----------------
        np.ndarray
            Pole tvaru ``(m,)`` vyplnene ``self.majority_``.
        """
        # assert  Ověřte, že model je natrénovaný (self.majority_ není None)
        raise NotImplementedError(
            "Ukol: doplnte MajorityClassBaseline.predict -- vetsinova trida pro kazdy vzorek."
        )
