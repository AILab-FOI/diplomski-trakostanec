#!/usr/bin/env python3
"""
Evaluacija modela na nezavisnom test skupu (test_data.jsonc).

Test skup je snimljen u zasebnoj sesiji, odvojeno od trening podataka.
Datoteka je podijeljena na sekcije oznacene komentarom (npr. //3v), a
oznaka sekcije sluzi kao tocna oznaka (ground truth).

Runtime brisanje spremnika nakon skoka je iskljuceno (cooldown na vrlo
veliku vrijednost) kako bi svaki prozor dao jednu predikciju i kako broj
predikcija ne bi ovisio o tome je li se okinula detekcija skoka.

"""

import argparse
import json
import os
import sys
from collections import deque, OrderedDict

import numpy as np

# omoguci 'import interface' neovisno o radnom direktoriju
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from interface import VoltageFaultPredictor


# naponske sekcije (za njih znamo tocnu naponsku razinu)
VOLTAGE_SECTIONS = ['3v', '6v', '9v', '12v', '15v', '18v']

# mapiranje sekcije u tocnu oznaku stanja uredaja
FAULT_LABEL = {
    '3v': 'normal', '6v': 'normal', '9v': 'normal',
    '12v': 'normal', '15v': 'normal', '18v': 'normal',
    'imbalance_fan': 'fan_imbalance',
    'fan_imbalance': 'fan_imbalance',   # alternativni naziv iste sekcije
    'movement': 'movement',
    'voltage_spike': 'voltage_spike',
}

FAULT_LABELS = ['normal', 'fan_imbalance', 'movement', 'voltage_spike']


def load_sections(path):
    """Vraca OrderedDict {naziv_sekcije: [zapisi...]} iz .jsonc datoteke."""
    sections = OrderedDict()
    current = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith('//'):
                current = line[2:].strip()
                sections[current] = []
                continue
            if current is None:
                continue
            sections[current].append(json.loads(line))
    return sections


def build_raw_vector(predictor, zapis):
    """Isti postupak kao add_sample: izvorne znacajke + izvedeni omjeri."""
    vrijednosti = [float(zapis.get(k, 0.0)) for k in predictor.raw_features]
    for _, num_key, den_key in predictor.ratio_defs:
        num = float(zapis.get(num_key, 0.0))
        den = float(zapis.get(den_key, 0.0))
        vrijednosti.append(num / (den + 1e-12))
    return vrijednosti


def predict_section(predictor, zapisi):
    """Resetira spremnike pa za svaki puni prozor vraca rezultat predict()."""
    predictor.buffer = deque(maxlen=predictor.window_size)
    predictor.baseline_buffer = []
    rezultati = []
    for zapis in zapisi:
        vec = build_raw_vector(predictor, zapis)
        predictor.buffer.append(vec)
        predictor.baseline_buffer.append(vec)
        if len(predictor.baseline_buffer) > predictor.baseline_max_size:
            predictor.baseline_buffer.pop(0)
        if len(predictor.buffer) < predictor.window_size:
            continue
        prozor = np.array(predictor.buffer, dtype=np.float32)
        voltage, v_conf, fault, f_conf, detail = predictor.predict(prozor)
        rezultati.append({
            'voltage': voltage,
            'fault': fault,
            'is_spike': bool(detail['is_voltage_spike']),
        })
    return rezultati


def confusion_matrix(parovi, oznake):
    """parovi: lista (tocno, predvideno) -> dict[tocno][predvideno] = broj."""
    M = {t: {p: 0 for p in oznake} for t in oznake}
    for tocno, pred in parovi:
        M.setdefault(tocno, {p: 0 for p in oznake})
        if pred not in M[tocno]:
            M[tocno][pred] = 0
        M[tocno][pred] += 1
    return M


def print_confusion(M, oznake):
    najveci = max((M[t][p] for t in oznake for p in oznake), default=0)
    w = max(max(len(o) for o in oznake), len(str(najveci))) + 2
    print("\nMatrica zabune (redak = tocno, stupac = predvideno):")
    print("".ljust(w) + "".join(o.rjust(w) for o in oznake))
    for t in oznake:
        print(t.ljust(w) + "".join(str(M[t][p]).rjust(w) for p in oznake))


def print_per_class_accuracy(M, oznake):
    print("\nTocnost po klasi:")
    uk_tocno = uk = 0
    for t in oznake:
        n = sum(M[t][p] for p in oznake)
        tocno = M[t].get(t, 0)
        uk_tocno += tocno
        uk += n
        acc = tocno / n if n else 0.0
        print(f"  {t:<16} {tocno:>4}/{n:<4} = {acc:.4f}")
    if uk:
        print(f"  {'UKUPNO':<16} {uk_tocno:>4}/{uk:<4} = {uk_tocno/uk:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', default=SCRIPT_DIR)
    parser.add_argument('--test-file',
                        default=os.path.join(SCRIPT_DIR, '..', 'training_data', 'test_data.jsonc'))
    args = parser.parse_args()

    predictor = VoltageFaultPredictor(args.model_dir)
    # iskljuci runtime brisanje spremnika -> svaki prozor daje jednu predikciju
    predictor.spike_cooldown_samples = 10 ** 9

    sections = load_sections(args.test_file)

    print("=" * 70)
    print("EVALUACIJA NA TEST SKUPU")
    print("Datoteka:", os.path.normpath(args.test_file))
    print("=" * 70)

    svi = OrderedDict()
    for naziv, zapisi in sections.items():
        svi[naziv] = predict_section(predictor, zapisi)
        n = len(svi[naziv])
        print(f"  sekcija {naziv:<15} zapisa={len(zapisi):>3}  prozora={n:>3}")

    # -- 1. Klasifikator naponske razine (samo naponske sekcije) ----------
    voltage_parovi = [(naziv, r['voltage'])
                      for naziv in VOLTAGE_SECTIONS
                      for r in svi.get(naziv, [])]
    Mv = confusion_matrix(voltage_parovi, predictor.voltage_classes)
    print("\n" + "=" * 70)
    print("KLASIFIKATOR NAPONSKE RAZINE")
    print("=" * 70)
    print_confusion(Mv, predictor.voltage_classes)
    print_per_class_accuracy(Mv, predictor.voltage_classes)

    # -- 2. Detektor nepravilnosti (kombinirani izlaz ML + pravila) -------
    fault_parovi = []
    for naziv, rezultati in svi.items():
        tocno = FAULT_LABEL.get(naziv)
        if tocno is None:
            print(f"  UPOZORENJE: sekcija '{naziv}' nije u FAULT_LABEL -> preskocena")
            continue
        fault_parovi.extend((tocno, r['fault']) for r in rezultati)
    Mf = confusion_matrix(fault_parovi, FAULT_LABELS)
    print("\n" + "=" * 70)
    print("DETEKTOR NEPRAVILNOSTI (kombinirani izlaz: ML detektor + pravila skoka)")
    print("=" * 70)
    print_confusion(Mf, FAULT_LABELS)
    print_per_class_accuracy(Mf, FAULT_LABELS)

    # -- 3. Dijagnostika okidanja pravila detekcije skoka -----------------
    print("\n" + "=" * 70)
    print("DETEKCIJA NAPONSKIH SKOKOVA (okidanje pravila is_spike po sekciji)")
    print("=" * 70)
    for naziv, rezultati in svi.items():
        n = len(rezultati)
        n_spike = sum(1 for r in rezultati if r['is_spike'])
        udio = n_spike / n if n else 0.0
        
        print(f"  {naziv:<15} is_spike={n_spike:>3}/{n:<3} ({udio:5.1%})")


if __name__ == '__main__':
    main()
