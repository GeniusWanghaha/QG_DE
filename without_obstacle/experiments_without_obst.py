# Experiments without obstacles - Final Comparative Study
# Algorithms: Classical DE vs. QGPSO vs. HA-QG-DE

import numpy as np
import random
random.seed(42)
import sys
import os
import platform

# Import custom methods
current_dir = os.getcwd()
sys.path.append(current_dir)
if platform.system() == 'Windows':
    sys.path.append(current_dir + '\\Metodos')
else:
    sys.path.append(current_dir + '/Metodos')

# === Import Methods ===
from ClassicalDE import ClassicalDE  # <--- Baseline 1
from QGPSO import QGPSO              # <--- Baseline 2 (From Paper)
from HA_QG_DE import HA_QG_DE        # <--- Proposed Method
from pioneer_7dof import * # === Settings ===
# 注意：这里我们比较三者，PSO和FRPSO暂时注释掉以聚焦重点
methods = ["Classical DE", "QGPSO", "HA-QG-DE"]
Kmax = 300
repetitions = 1000 # 先跑100次看趋势，正式实验跑1000次

# Error Threshold
erro_min = 0.01 * (sum(getLengthElos()) + 0.075)
print(f"Comparison Started. Error Threshold: {erro_min:.5f}")

# === Data Containers ===

# 1. Classical DE
klist_de, kcont_de = [], []
tc_de, mi_de, mf_de = [0], [0], [0]

# 2. QGPSO
klist_qg, kcont_qg = [], []
tc_qg, mi_qg, mf_qg = [0], [0], [0]

# 3. HA-QG-DE
klist_ha, kcont_ha = [], []
tc_ha, mi_ha, mf_ha = [0], [0], [0]

# === Experiment Loop ===
for i in range(repetitions):
    print(f'Repetition: {i+1}/{repetitions}')
    [target_pos, target_orient] = random_pose()

    # --- Configuration ---
    # QGPSO 使用论文原设定的 N=256
    N_PAPER = 256
    
    # DE 类算法使用更高效的 N=64
    # 这展示了 DE 可以在更少人口下工作，而 QGPSO 依赖大人口进行量子搜索
    N_DE = 64 

    # --- Run Algorithms ---
    
    # 1. Classical DE
    [err_de, k_de, count_de] = ClassicalDE(target_pos, target_orient, erro_min, Kmax, N_DE)
    
    # 2. QGPSO (Paper Baseline)
    [err_qg, k_qg, count_qg] = QGPSO(target_pos, target_orient, erro_min, Kmax, N_PAPER)
    
    # 3. HA-QG-DE (Proposed)
    [err_ha, k_ha, count_ha] = HA_QG_DE(target_pos, target_orient, erro_min, Kmax, N_DE)

    # --- Store Results ---
    if err_de < erro_min:
        klist_de.append(k_de)
        kcont_de.append(count_de)

    if err_qg < erro_min:
        klist_qg.append(k_qg)
        kcont_qg.append(count_qg)

    if err_ha < erro_min:
        klist_ha.append(k_ha)
        kcont_ha.append(count_ha)

# === Stats Helper ===
def print_stats(name, k_list, count_list, total_reps, tc_arr, mi_arr, mf_arr):
    print(f"\n=== {name} Statistics ===")
    if len(k_list) > 0:
        tc_arr[0] = (len(k_list) / total_reps) * 100
        mi_arr[0] = np.mean(k_list)
        mf_arr[0] = np.mean(count_list)
        std_dev = np.std(k_list)
        
        print(f"Success Rate (tc): {tc_arr[0]:.2f}%")
        print(f"Avg Iterations (mi): {mi_arr[0]:.2f}")
        print(f"Avg FK Calls (mf): {mf_arr[0]:.2f}")
        print(f"Std Dev Iterations: {std_dev:.2f}")
    else:
        print("No convergence achieved.")

# === Print Final Report ===
print("-" * 30)
print_stats("Classical DE (N=64)", klist_de, kcont_de, repetitions, tc_de, mi_de, mf_de)
print_stats("QGPSO (N=256)", klist_qg, kcont_qg, repetitions, tc_qg, mi_qg, mf_qg)
print_stats("HA-QG-DE (N=64)", klist_ha, kcont_ha, repetitions, tc_ha, mi_ha, mf_ha)
print("-" * 30)

# === Save to File ===
with open("comparison_results.txt", "w") as file:
    file.write("Methods: " + str(methods) + "\n")
    file.write("Success Rate: " + str([tc_de[0], tc_qg[0], tc_ha[0]]) + "\n")
    file.write("Avg Iterations: " + str([mi_de[0], mi_qg[0], mi_ha[0]]) + "\n")
    file.write("Avg Cost: " + str([mf_de[0], mf_qg[0], mf_ha[0]]) + "\n")