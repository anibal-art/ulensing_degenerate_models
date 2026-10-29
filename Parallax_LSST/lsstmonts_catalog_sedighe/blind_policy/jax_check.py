"""Chequeo de JAX en CHE: version, CPU, float64, rendimiento por lotes y que pyLIMA/roman_rubin sigan importando."""
import os
import platform
import sys
import time

print("python", platform.python_version(), "|", platform.machine())
flags = ""
try:
    flags = open("/proc/cpuinfo").read()
except Exception:
    pass
print("cpu avx:", " avx " in flags or " avx\n" in flags, "| avx2:", "avx2" in flags, "| avx512f:", "avx512f" in flags)
import numpy as np
import scipy
print("numpy", np.__version__, "| scipy", scipy.__version__, "| numpy desde", os.path.dirname(np.__file__))

import jax
import jaxlib
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
print("jax", jax.__version__, "| jaxlib", jaxlib.__version__, "| dispositivos", jax.devices())

rng = np.random.default_rng(0)
t = jnp.asarray(np.sort(rng.uniform(0.0, 1000.0, 400)))
yobs = jnp.asarray(1.0 + 0.01 * rng.normal(size=400))


def mag(u):
    return (u * u + 2.0) / (u * jnp.sqrt(u * u + 4.0))


def chi2(p):
    t0, u0, tE = p
    u = jnp.sqrt(u0 ** 2 + ((t - t0) / tE) ** 2)
    r = (mag(u) - yobs) / 0.01
    return jnp.sum(r * r)


f = jax.jit(jax.vmap(chi2))
J = jax.jit(jax.vmap(jax.jacfwd(chi2)))
P = jnp.asarray(np.column_stack([rng.uniform(0, 1000, 5000), rng.uniform(0.01, 1, 5000), rng.uniform(5, 300, 5000)]))
print("float64:", f(P).dtype)
f(P).block_until_ready(); J(P).block_until_ready()
w0 = time.time()
for _ in range(10):
    f(P).block_until_ready()
w1 = time.time()
for _ in range(10):
    J(P).block_until_ready()
w2 = time.time()
print(f"chi2 por lotes: {1e6 * (w1 - w0) / 10 / 5000:.2f} us por conjunto de parametros (400 epocas)")
print(f"jacobiano por lotes: {1e6 * (w2 - w1) / 10 / 5000:.2f} us por conjunto de parametros")

sys.path.insert(0, os.environ.get("ROMAN_RUBIN_DIR", "."))
try:
    import pyLIMA
    import fitting.fit_event  # noqa: F401
    import fitting.flux_profile  # noqa: F401
    print("pyLIMA", getattr(pyLIMA, "__version__", "?"), "| roman_rubin fitting importa OK")
except Exception as exc:
    print("FALLA import pyLIMA/roman_rubin:", type(exc).__name__, exc)
print("JAX_CHECK_OK")
