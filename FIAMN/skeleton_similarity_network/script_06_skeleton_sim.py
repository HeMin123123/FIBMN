import re
import math
import numpy as np
from typing import List, Dict, Tuple
from itertools import combinations

# ===================== Core Configuration =====================
COS_SIM_THRESHOLD = 0.9  # Cosine similarity threshold used to construct edges
ENTROPY_SIM_THRESHOLD = 0.75  # Spectral entropy similarity threshold used to determine solid/dashed edges
MZ_TOLERANCE_DA = 0.01  # Mass tolerance in Da


def calculate_entropy(intensities: np.ndarray) -> float:
    """Calculate the spectral entropy of a normalized intensity distribution."""
    if len(intensities) <= 1:
        return 0.0
    prob = intensities / np.sum(intensities)
    return -np.sum(prob * np.log(prob + 1e-12))


def get_entropy_similarity(peaks1: Dict[float, float], peaks2: Dict[float, float]) -> float:
    """
    Implement the Entropy Similarity algorithm described by Li et al. (2021).
    """
    p1_vals = np.array(list(peaks1.values()))
    p2_vals = np.array(list(peaks2.values()))
    s_a = calculate_entropy(p1_vals)
    s_b = calculate_entropy(p2_vals)

    # Normalize each spectrum so that the total intensity is 1.0
    p1_norm = {m: i / np.sum(p1_vals) for m, i in peaks1.items()}
    p2_norm = {m: i / np.sum(p2_vals) for m, i in peaks2.items()}

    merged_peaks = {}
    matched_p2 = set()

    # Peak alignment and merging logic
    for mz1, int1 in p1_norm.items():
        found = False
        for mz2, int2 in p2_norm.items():
            if abs(mz1 - mz2) <= MZ_TOLERANCE_DA:
                merged_peaks[mz1] = int1 + int2
                matched_p2.add(mz2)
                found = True
                break
        if not found:
            merged_peaks[mz1] = int1

    for mz2, int2 in p2_norm.items():
        if mz2 not in matched_p2:
            merged_peaks[mz2] = int2

    # Calculate the entropy of the mixed spectrum S(A+B).
    # The total intensity after merging is 2.0, so it needs to be normalized again.
    mixed_intensities = np.array(list(merged_peaks.values())) / 2.0
    s_ab = calculate_entropy(mixed_intensities)

    # Formula based on the Nature Methods publication
    sim = 1 - (2 * s_ab - s_a - s_b) / np.log(4)
    return max(0.0, float(sim))


def cosine_similarity(peaks1: Dict[float, float], peaks2: Dict[float, float]) -> float:
    """Calculate the basic cosine similarity between two spectra."""
    keys1, keys2 = list(peaks1.keys()), list(peaks2.keys())
    dot_product, matched = 0.0, set()

    for mz1, int1 in peaks1.items():
        for idx2, mz2 in enumerate(keys2):
            if idx2 not in matched and abs(mz1 - mz2) <= MZ_TOLERANCE_DA:
                dot_product += int1 * peaks2[mz2]
                matched.add(idx2)
                break

    n1 = math.sqrt(sum(i ** 2 for i in peaks1.values()))
    n2 = math.sqrt(sum(i ** 2 for i in peaks2.values()))

    return dot_product / (n1 * n2) if n1 and n2 else 0.0


def parse_mgf(file_path: str) -> List[Dict]:
    """Parse an MGF file."""
    mgf_entries = []
    current_entry, peaks = None, []

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()

            if not line or line.startswith('BEGIN IONS'):
                current_entry, peaks = {}, []
                continue

            if line.startswith('END IONS'):
                if current_entry is not None and peaks:
                    current_entry['peaks'] = dict(peaks)
                    mgf_entries.append(current_entry)
                continue

            if '=' in line:
                key, value = line.split('=', 1)
                current_entry[key.strip()] = value.strip()

            elif re.match(r'^\d+\.?\d*\s+\d+\.?\d*$', line):
                mz, intensity = map(float, line.split())
                peaks.append((mz, intensity))

    return mgf_entries


def save_cytoscape_xgmml(file_path: str, all_nodes: List[Dict], edges: List[Dict]):
    """Generate an XGMML file. Node labels are split into two lines: m/z and RT(s)."""
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<graph xmlns="http://www.cs.rpi.edu/XGMML" directed="0" label="Diterpene Entropy Network">\n')

        for node in all_nodes:
            # Format the node label:
            # first line: m/z
            # second line: RT + 's'
            # &#10; is the XML line-break character
            label = f"{node['pepmass']:.2f}&#10;{node['retention_time']}s"

            f.write(f'  <node id="{node["id"]}" label="{label}">\n')
            f.write(f'    <att name="pepmass" type="real" value="{node["pepmass"]}"/>\n')
            f.write(f'    <att name="rt" type="integer" value="{node["retention_time"]}"/>\n')
            f.write(f'    <att name="spectral_entropy" type="real" value="{node["entropy"]}"/>\n')
            f.write('  </node>\n')

        for i, edge in enumerate(edges):
            f.write(f'  <edge id="{i}" source="{edge["source"]}" target="{edge["target"]}">\n')
            f.write(f'    <att name="cosine_similarity" type="real" value="{edge["cos_sim"]}"/>\n')
            f.write(f'    <att name="entropy_similarity" type="real" value="{edge["ent_sim"]}"/>\n')

            # Edge style logic:
            # use dashed lines when the entropy similarity does not reach the threshold
            line_style = "dash" if edge["ent_sim"] < ENTROPY_SIM_THRESHOLD else "solid"
            f.write(f'    <att name="line_style" type="string" value="{line_style}"/>\n')
            f.write('  </edge>\n')

        f.write('</graph>\n')


def run_pipeline(input_mgf: str, output_xgmml: str):
    print("Parsing spectra and calculating spectral entropy similarity based on Nature Methods 2021...")

    entries = parse_mgf(input_mgf)
    processed_data = []

    for entry in entries:
        pepmass_val = float(entry.get('PEPMASS', '0').split()[0])
        rt_val = int(round(float(entry.get('RTINSECONDS', '0'))))
        sid = f"{pepmass_val:.2f}-{rt_val}"
        peaks = entry['peaks']

        processed_data.append({
            'id': sid,
            'peaks': peaks,
            'entropy': calculate_entropy(np.array(list(peaks.values()))),
            'pepmass': pepmass_val,
            'retention_time': rt_val
        })

    edges = []

    for (i, d1), (j, d2) in combinations(enumerate(processed_data), 2):
        cos_sim = cosine_similarity(d1['peaks'], d2['peaks'])

        # Create an edge only when the cosine similarity reaches the threshold
        if cos_sim >= COS_SIM_THRESHOLD:
            # Calculate the spectral entropy similarity
            ent_sim = get_entropy_similarity(d1['peaks'], d2['peaks'])

            edges.append({
                'source': d1['id'],
                'target': d2['id'],
                'cos_sim': round(cos_sim, 4),
                'ent_sim': round(ent_sim, 4)
            })

    save_cytoscape_xgmml(output_xgmml, processed_data, edges)

    print(f"Processing completed! Network file generated: {output_xgmml}")


if __name__ == "__main__":
    # Make sure the input file name is correct
    run_pipeline("skeleton_fragment_filter.mgf", "skeleton_network_v2.xgmml")
