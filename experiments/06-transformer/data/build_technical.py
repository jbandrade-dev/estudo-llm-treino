"""Corpus técnico sintético PT-BR da trilha 06 (issue #17), versionado à parte.

Gerador determinístico (sem rede, sem dados externos, sem relação com
``engmath.generate``): famílias de modelos de texto de engenharia com
números, unidades, símbolos (², ³, ±, ≤, ≥, ×, °, Ω, μ, π, √, Δ, σ), trechos
JSON e pseudo-código. Os valores numéricos são calculados, não inventados.

    python experiments/06-transformer/data/build_technical.py

Unidade de split = família de modelo (``family``): famílias inteiras vão para
train, val ou test, como o gerador seed 3407 da EngMath-01 separa templates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "technical"
TRANSFORM_VERSION = "technical-synth/1"
SEED = 20261216
RECORDS_PER_FAMILY = 60
ITEMS_PER_RECORD = (3, 6)


def br(x: float, nd: int = 2) -> str:
    """Número no formato brasileiro (vírgula decimal, sem separador de milhar)."""
    s = ("%." + str(nd) + "f") % x
    return s.replace(".", ",")


def f_tensao(r):
    F = r.randint(5, 400) * 100
    b, h = r.randint(10, 80), r.randint(10, 120)
    A = b * h
    s = F / A
    return r.choice([
        "Uma barra de seção retangular {b} mm × {h} mm recebe força axial F = {F} N. A área é A = {A} mm² e a tensão normal vale σ = F/A = {s} MPa.",
        "Tensão normal: σ = F / A. Com F = {F} N e A = {b} × {h} = {A} mm², obtemos σ ≈ {s} MPa (1 N/mm² = 1 MPa).",
    ]).format(b=b, h=h, F=F, A=A, s=br(s))


def f_conversao(r):
    mm = r.randint(1, 5000)
    return r.choice([
        "Conversão de unidades: {mm} mm = {cm} cm = {m} m. Lembre que 1 m = 1000 mm e 1 cm = 10 mm.",
        "Para converter {mm} mm em metros, divida por 1000: {m} m. Em centímetros, divida por 10: {cm} cm.",
    ]).format(mm=mm, cm=br(mm / 10, 1), m=br(mm / 1000, 3))


def f_ohm(r):
    R = r.choice([10, 22, 47, 100, 220, 470, 1000, 2200])
    I = r.randint(1, 200) / 1000
    V = R * I
    P = V * I
    return r.choice([
        "Lei de Ohm: V = R·I. Um resistor de {R} Ω percorrido por {I} A tem queda de tensão V = {V} V e dissipa P = V·I = {P} W.",
        "Com R = {R} Ω e I = {Ima} mA, a tensão é V = {V} V; a potência dissipada é P = I²·R = {P} W.",
    ]).format(R=R, I=br(I, 3), Ima=int(round(I * 1000)), V=br(V, 2), P=br(P, 3))


def f_area_circulo(r):
    d = r.randint(4, 300)
    A = math.pi * d * d / 4
    return r.choice([
        "Área de um círculo de diâmetro d = {d} mm: A = π·d²/4 = {A} mm².",
        "Um furo de Ø{d} mm remove A = π × ({d}/2)² ≈ {A} mm² de material.",
    ]).format(d=d, A=br(A, 1))


def f_dilatacao(r):
    L0 = r.randint(1, 50) * 100
    alpha = r.choice([(12, "aço"), (23, "alumínio"), (17, "cobre")])
    dT = r.randint(5, 80)
    dL = alpha[0] * 1e-6 * L0 * dT
    return ("Dilatação térmica linear do {mat}: ΔL = α·L₀·ΔT, com α = {a}×10⁻⁶ /°C, L₀ = {L0} mm e ΔT = {dT} °C. "
            "Resultado: ΔL ≈ {dL} mm.").format(mat=alpha[1], a=alpha[0], L0=L0, dT=dT, dL=br(dL, 3))


def f_massa(r):
    a, b, c = r.randint(100, 2750), r.randint(100, 1850), r.choice([6, 9, 12, 15, 18, 25])
    rho = r.choice([(600, "MDF"), (7850, "aço"), (2700, "alumínio")])
    V = a * b * c * 1e-9
    m = V * rho[0]
    return ("Massa de uma chapa de {mat} {a} × {b} × {c} mm: V = {V} m³; com ρ = {rho} kg/m³, m = ρ·V ≈ {m} kg.").format(
        mat=rho[1], a=a, b=b, c=c, V=br(V, 5), rho=rho[0], m=br(m, 2))


def f_json(r):
    w, h = r.randint(100, 2750), r.randint(100, 1850)
    t = r.choice([6, 15, 18, 25])
    q = r.randint(1, 40)
    obj = {"peca": "P%03d" % r.randint(1, 999), "largura_mm": w, "altura_mm": h, "espessura_mm": t, "quantidade": q,
           "area_total_m2": round(w * h * q / 1e6, 3)}
    return "Registro em JSON da peça (área total = largura × altura × quantidade / 10⁶):\n" + json.dumps(obj, ensure_ascii=False)


def f_codigo(r):
    n = r.randint(2, 9)
    vals = [r.randint(1, 99) for _ in range(n)]
    return ("Pseudo-código para a média de {n} medições:\nvalores = {v}\nmedia = sum(valores) / len(valores)  # = {m}\n"
            "if media >= 50: print(\"acima\") else: print(\"abaixo\")").format(n=n, v=vals, m=br(sum(vals) / n, 2))


def f_pressao(r):
    F = r.randint(1, 500) * 10
    A = r.randint(1, 100) / 100
    return ("Pressão é força por área: p = F/A. Com F = {F} N sobre A = {A} m², p = {p} Pa = {kpa} kPa.").format(
        F=F, A=br(A, 2), p=br(F / A, 1), kpa=br(F / A / 1000, 3))


def f_vazao(r):
    d = r.choice([20, 25, 32, 40, 50, 75, 100])
    v = r.randint(5, 30) / 10
    A = math.pi * (d / 1000) ** 2 / 4
    Q = A * v
    return ("Vazão em tubo de diâmetro interno {d} mm com velocidade média v = {v} m/s: Q = A·v = {Q} m³/s ≈ {L} L/s.").format(
        d=d, v=br(v, 1), Q=br(Q, 5), L=br(Q * 1000, 2))


def f_tolerancia(r):
    n = r.randint(10, 900)
    t = r.choice([0.05, 0.1, 0.2, 0.5])
    med = n + r.uniform(-2 * t, 2 * t)
    ok = abs(med - n) <= t
    return ("Cota nominal {n} ± {t} mm; medida {med} mm. Como |{med} − {n}| {cmp} {t}, a peça está {st}.").format(
        n=n, t=br(t, 2), med=br(med, 2), cmp="≤" if ok else ">", st="dentro da tolerância" if ok else "fora da tolerância")


def f_viga(r):
    P = r.randint(1, 50) * 100
    L = r.randint(1, 6) * 1000
    M = P * L / 4
    return ("Viga biapoiada de vão L = {L} mm com carga concentrada P = {P} N no meio: momento fletor máximo "
            "M = P·L/4 = {M} N·mm.").format(L=L, P=P, M=int(M))


def f_energia(r):
    Pw = r.choice([60, 100, 750, 1500, 2200])
    h = r.randint(1, 24)
    d = r.randint(1, 30)
    kwh = Pw * h * d / 1000
    return ("Consumo de energia: E = P·t. Equipamento de {P} W ligado {h} h por dia durante {d} dias consome {E} kWh.").format(
        P=Pw, h=h, d=d, E=br(kwh, 2))


def f_temperatura(r):
    c = r.randint(-40, 300)
    return ("Conversão de temperatura: {c} °C = {f} °F = {k} K, usando F = 1,8·C + 32 e K = C + 273,15.").format(
        c=c, f=br(1.8 * c + 32, 1), k=br(c + 273.15, 2))


def f_pitagoras(r):
    a, b = r.randint(3, 400), r.randint(3, 400)
    return ("Diagonal de um retângulo {a} × {b} mm: d = √(a² + b²) = √({s}) ≈ {d} mm.").format(
        a=a, b=b, s=a * a + b * b, d=br(math.sqrt(a * a + b * b), 2))


def f_kerf(r):
    n = r.randint(2, 20)
    k = r.choice([3, 3.2, 4])
    L = r.randint(500, 2750)
    usable = L - (n - 1) * k
    return ("Corte com serra de kerf {k} mm: {n} peças em uma régua de {L} mm consomem ({n} − 1) × {k} = {perda} mm de perda; "
            "sobram {u} mm para as peças.").format(k=br(k, 1), n=n, L=L, perda=br((n - 1) * k, 1), u=br(usable, 1))


def f_porcentagem(r):
    total = r.randint(100, 10000)
    p = r.randint(1, 99)
    return ("Aproveitamento: {p}% de {t} m² correspondem a {v} m²; a perda é {q}% ({w} m²).").format(
        p=p, t=total, v=br(total * p / 100, 2), q=100 - p, w=br(total * (100 - p) / 100, 2))


def f_torque(r):
    F = r.randint(10, 500)
    d = r.randint(5, 100) / 100
    return ("Torque: τ = F·d. Uma força de {F} N aplicada a {d} m do eixo gera τ = {t} N·m.").format(
        F=F, d=br(d, 2), t=br(F * d, 2))


def f_capacitor(r):
    C = r.choice([1, 2.2, 4.7, 10, 47, 100])
    V = r.choice([5, 12, 24, 48])
    E = 0.5 * C * 1e-6 * V * V
    return ("Energia armazenada em um capacitor de {C} μF carregado a {V} V: E = ½·C·V² = {E} mJ.").format(
        C=br(C, 1), V=V, E=br(E * 1000, 4))


def f_velocidade(r):
    d = r.randint(1, 500)
    t = r.randint(1, 300)
    v = d / t
    return ("Velocidade média: v = Δs/Δt = {d} m / {t} s = {v} m/s = {k} km/h.").format(d=d, t=t, v=br(v, 3), k=br(v * 3.6, 2))


def f_desigualdade(r):
    a = r.randint(1, 50)
    b = r.randint(a + 1, 120)
    return ("Restrição de projeto: {a} mm ≤ x ≤ {b} mm. O intervalo admissível tem amplitude {d} mm e ponto médio {m} mm.").format(
        a=a, b=b, d=b - a, m=br((a + b) / 2, 1))


def f_densidade_lista(r):
    itens = r.sample([("aço", 7850), ("alumínio", 2700), ("cobre", 8960), ("MDF", 600), ("vidro", 2500), ("água", 1000)], 3)
    linhas = "\n".join("- %s: ρ = %d kg/m³" % (n, d) for n, d in itens)
    maior = max(itens, key=lambda x: x[1])
    return "Tabela de densidades aproximadas:\n%s\nO mais denso da lista é %s." % (linhas, maior[0])


def f_regra3(r):
    a = r.randint(2, 20)
    b = r.randint(10, 500)
    c = r.randint(2, 40)
    return ("Regra de três: se {a} peças custam R$ {b},00, então {c} peças custam {c} × {b}/{a} = R$ {v}.").format(
        a=a, b=b, c=c, v=br(c * b / a, 2))


def f_escala(r):
    e = r.choice([10, 20, 25, 50, 100])
    d = r.randint(1, 300)
    return ("Desenho na escala 1:{e}: {d} mm no papel equivalem a {d} × {e} = {real} mm ({m} m) na peça real.").format(
        e=e, d=d, real=d * e, m=br(d * e / 1000, 3))


FAMILIES = {name[2:]: fn for name, fn in sorted(globals().items()) if name.startswith("f_") and callable(fn)}


def split_of(families: list[str]) -> dict[str, str]:
    order = sorted(families, key=lambda f: hashlib.sha256((TRANSFORM_VERSION + ":" + f).encode()).hexdigest())
    n = len(order)
    n_test = max(1, round(n * 0.125))
    n_val = max(1, round(n * 0.125))
    return {f: ("test" if i < n_test else "val" if i < n_test + n_val else "train") for i, f in enumerate(order)}


def build(out_dir: Path) -> dict:
    assignment = split_of(list(FAMILIES))
    rows = {"train": [], "val": [], "test": []}
    for fam, fn in FAMILIES.items():
        seen = set()
        for i in range(RECORDS_PER_FAMILY):
            r = random.Random("%s:%s:%d" % (SEED, fam, i))
            k = r.randint(*ITEMS_PER_RECORD)
            text = "\n".join(fn(r) for _ in range(k))
            if text in seen:  # pragma: no cover - improvável
                continue
            seen.add(text)
            rows[assignment[fam]].append({"id": "%s#%03d" % (fam, i), "family": fam, "text": text})
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        payload = "".join(json.dumps(x, ensure_ascii=False, sort_keys=True) + "\n" for x in rs)
        (out_dir / ("%s.jsonl" % split)).write_bytes(payload.encode("utf-8"))
    return {"assignment": assignment, "records": {k: len(v) for k, v in rows.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    print(json.dumps(build(args.out), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
