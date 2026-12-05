"""Hlasky pipeline -- jednotne vypisy do konzole (PREDVYPLNENO).

Jde o orchestraci pipeline ``cviceni_13.py``, kterou student neupravuje.
Lezi mimo ``src/`` (studentske ukoly) i ``dataio/`` (data, konfigurace,
grafy), protoze nepatri k zadne z techto vrstev. Smer zavislosti je
``utils`` -> ``src``, ``dataio`` a nikdy naopak: ``src/`` ani ``dataio/``
o ``utils/`` nevi.

Vsechny hlasky maji pevne znacky (``[NENI HOTOVO]``, ``[CHYBA IMPLEMENTACE]``,
``[CHYBA DAT]``, ``[PRESKOCENO]``, ``[OK]``, ``[CHYBA]``), podle kterych se da
vystup pipeline prohledavat.
"""

from __future__ import annotations


def banner(text: str) -> None:
    """Vypise oddelovaci nadpis faze pipeline.

    Parametry
    ---------
    text : str
        Text nadpisu.
    """
    print("\n" + "=" * 78)
    print(f"  {text}")
    print("=" * 78)


def report_not_done(exc: NotImplementedError) -> None:
    """Vypise hlasku, kdyz faze narazi na nedokonceny ukol.

    Parametry
    ---------
    exc : NotImplementedError
        Vyjimka s textem ``Úkol: ...``.
    """
    print(f"  [NENI HOTOVO] {exc}")
    print("  -> Tuto cast dokoncite v ramci ukolu; pipeline pokracuje dal.")


def report_implementation_error(exc: Exception) -> None:
    """Vypise hlasku, kdyz dokoncena cast selze (assert, tvar, preklep, spatny index).

    Parametry
    ---------
    exc : Exception
        Zachycena vyjimka.
    """
    print(f"  [CHYBA IMPLEMENTACE] {type(exc).__name__}: {exc}")
    print("  -> Zkontrolujte svuj kod (tvary poli, asserty, indexy, jmena atributu; "
          "README, Pokyny k vypracovani); pipeline pokracuje dal.")


def report_data_error(exc: Exception) -> None:
    """Vypise hlasku o chybe pri priprave dat (nevhodne parametry dat v konfiguraci).

    Parametry
    ---------
    exc : Exception
        Zachycena vyjimka; u ``ValueError`` se vypise jen jeji (ceska) hlaska,
        u ostatnich i jmeno typu.
    """
    if isinstance(exc, ValueError):
        print(f"  [CHYBA DAT] {exc}")
    else:
        print(f"  [CHYBA DAT] {type(exc).__name__}: {exc}")


def report_skipped(reason: str) -> None:
    """Vypise hlasku o preskocene fazi, jejiz vstup se nepodarilo ziskat.

    Parametry
    ---------
    reason : str
        Proc se faze preskakuje.
    """
    print(f"  [PRESKOCENO] {reason}")


def report_check(ok: bool, text_ok: str, text_fail: str) -> None:
    """Vypise vysledek kontroly se znackou ``[OK]`` nebo ``[CHYBA]``.

    Parametry
    ---------
    ok : bool
        Vysledek kontroly.
    text_ok, text_fail : str
        Text pro uspech a neuspech.
    """
    print(f"  [OK] {text_ok}" if ok else f"  [CHYBA] {text_fail}")
