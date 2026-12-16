import numpy as np
from astropy.coordinates import (
    SkyCoord,
    CartesianRepresentation,
    get_body_barycentric_posvel,
)
from astropy.time import Time
import astropy.units as u

t = np.linspace(0, 365.2425, 1001)
omega = 2*np.pi/365.2425
incl = np.pi/3

# Literal translation of Sedighe's C++ projection.
def sedighe_projection(l, b):

    tet = np.deg2rad(360-l)
    b = np.deg2rad(b)

    if tet > np.pi:
        tet -= 2*np.pi

    delta = np.pi-abs(tet)

    if tet < 0:
        delta *= -1

    x = np.sin(omega*t+np.pi/2)
    y = -np.cos(omega*t+np.pi/2)

    n1 = np.cos(incl)*x*np.sin(delta)-y*np.cos(delta)

    vx = -np.cos(incl)*x*np.cos(delta)-y*np.sin(delta)

    n2 = -np.sin(b)*vx+np.cos(b)*np.sin(incl)*x

    return np.column_stack([n1,n2])


# Reconstruct XYZ from independent lines of sight.
P0 = sedighe_projection(0,0)
P90 = sedighe_projection(90,0)
PN = sedighe_projection(0,90)

X = -P90[:,0]
Y = P0[:,0]
Z = P0[:,1]

orbit = np.column_stack([X,Y,Z])

np.testing.assert_allclose(Y,PN[:,0],atol=1e-12)
np.testing.assert_allclose(-X,PN[:,1],atol=1e-12)

# Validate the reconstructed orbit for arbitrary directions.
rng = np.random.default_rng(42)
errors = []

for l,b in zip(
    rng.uniform(0,360,100),
    rng.uniform(-90,90,100)
):

    lr,br = np.deg2rad([l,b])

    e_l = np.array([
        -np.sin(lr),np.cos(lr),0
    ])

    e_b = np.array([
        -np.sin(br)*np.cos(lr),
        -np.sin(br)*np.sin(lr),
        np.cos(br)
    ])

    projected = orbit @ np.column_stack([e_l,e_b])
    original = sedighe_projection(l,b)

    errors.append(np.max(np.abs(projected-original)))

print("Maximum projection error:",max(errors))
assert max(errors)<1e-12

# Sedighe orbital plane.
def unit(v):
    return v/np.linalg.norm(v)

normal_s = unit(np.cross(orbit[0],orbit[250]))

# Real heliocentric Earth orbit.
epoch = Time(2461208.7013803166,format="jd")

earth,vearth = get_body_barycentric_posvel("earth",epoch)
sun,vsun = get_body_barycentric_posvel("sun",epoch)

r = (earth.xyz-sun.xyz).to_value(u.au)
v = (vearth.xyz-vsun.xyz).to_value(u.au/u.day)

normal_r = unit(np.cross(r,v))

rep = CartesianRepresentation(normal_r*u.one)

normal_r = SkyCoord(
    rep,frame="icrs"
).galactic.cartesian.xyz.value

def describe(name,n):

    l = np.degrees(np.arctan2(n[1],n[0]))%360
    b = np.degrees(np.arcsin(n[2]))

    print(name)
    print("  Normal:",n)
    print("  Pole longitude:",l)
    print("  Pole latitude:",b)
    print("  Inclination:",90-b)

describe("Sedighe",normal_s)
describe("Astropy",normal_r)

angle = np.degrees(np.arccos(
    np.clip(normal_s @ normal_r,-1,1)
))

print("Angle between normals:",angle)
print("Angle between orbital planes:",min(angle,180-angle))
