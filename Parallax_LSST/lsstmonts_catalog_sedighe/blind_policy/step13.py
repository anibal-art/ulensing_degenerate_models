"""Paso 13: mismo resultado, menos tiempo por ajuste (resultados identicos bit a bit).

fitting/flux_profile.py (bounded_profile_ftotal_2d):
- _clip usa min/max sobre floats de Python en lugar de np.clip sobre
  escalares (mismo valor, tambien para NaN); el perfil pasa de ~120 a ~40 us.
fitting/fit_event.py:
- registra una vez la unidad "JD" (= dia) en astropy. pyLIMA declara la
  columna de tiempo de cada telescopio con la unidad "JD", que astropy no
  conoce: en cada telescopio astropy arma sugerencias "did you mean"
  (~10 ms) y guarda una UnrecognizedUnit. Con "JD" registrada el parseo es
  inmediato; los valores (.value) no cambian. Crear el Event pasa de ~29 a
  ~6 ms.
Aborta sin escribir nada si algun texto esperado no aparece exactamente.
"""
import ast
from pathlib import Path

T = {}


def text(p):
    if p not in T:
        T[p] = Path(p).read_text()
    return T[p]


def edit(p, old, new, count=1):
    t = text(p)
    n = t.count(old)
    assert n == count, f"{p}: esperaba {count} x {old[:70]!r}, hay {n}"
    T[p] = t.replace(old, new)


edit("fitting/flux_profile.py", """    def _clip(value):
        return float(np.clip(value, 0.0, fmax))
""", """    def _clip(value):
        # Same value as float(np.clip(value, 0.0, fmax)) (NaN included);
        # min/max on Python floats avoids the np.clip call overhead.
        return min(max(float(value), 0.0), fmax)
""")

edit("fitting/fit_event.py", """import numpy as np
from pyLIMA import event
from pyLIMA import telescopes
""", """import astropy.units as u
import numpy as np
from pyLIMA import event
from pyLIMA import telescopes


def _register_jd_unit():
    \"\"\"
    Register "JD" (= day) as an astropy unit, once.

    pyLIMA declares the time column of every telescope with the unit string
    "JD", which astropy does not know: each telescope then pays ~10 ms for
    astropy's "did you mean" suggestions and stores an UnrecognizedUnit.
    With "JD" registered the parse is immediate; the stored values (.value)
    are unchanged.
    \"\"\"
    try:
        u.Unit("JD")
    except ValueError:
        u.add_enabled_units([u.def_unit("JD", u.day)])


_register_jd_unit()
""")

for q, s_ in T.items():
    ast.parse(s_)
for q, s_ in T.items():
    Path(q).write_text(s_)
for q in sorted(T):
    print("modificado:", q)
