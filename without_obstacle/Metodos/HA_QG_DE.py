# === HA-QG-DE: Hybrid Adaptive Quantum-Grover Differential Evolution ===
# Version: 2.0 (Optimized with Jittered-F and Stagnation Restart)

# === Import Python libraries ===
import random
random.seed(42)  # Set seed for reproducibility
import numpy as np
np.random.seed(42)

# === Import custom functions ===
from funcoes import distancia, orientacao

# === Import manipulator functions ===
# 注意：这里默认导入 pioneer_7dof (7-DoF)
# 如果在 15-DoF 实验中，请修改为: from manipulador_15dof import *
from pioneer_7dof import * 
class HA_QG_DE_Solver:
    def __init__(self, target_pos, target_orient, n_particles, n_dim, limits, erro_min, k_max):
        self.o = target_pos
        self.o2 = target_orient
        self.N = n_particles
        self.D = n_dim
        self.L = limits
        self.epsilon = erro_min
        self.max_gen = k_max

        # --- DE Standard Parameters ---
        self.F = 0.5
        self.CR = 0.9

        # --- Hybrid Strategy Parameters ---
        # 动态设定切换阈值 (Phase 1 -> Phase 2)
        self.switch_threshold = 0.01 * (sum(getLengthElos()) + 0.075) 
        if self.switch_threshold < self.epsilon * 2: 
             self.switch_threshold = self.epsilon * 5

        # 状态机参数
        self.stagnation_limit_switch = 10 # 用于触发 Quantum 策略切换的停滞计数
        self.stagnation_counter_switch = 0
        self.use_durr_hoyer = False
        
        # --- Initialization ---
        self.pop = np.zeros((self.N, self.D))
        for i in range(self.N):
            for j in range(self.D):
                self.pop[i, j] = random.uniform(-self.L[j], self.L[j])
        
        # Initial Evaluation
        self.fitness = np.zeros(self.N)
        self.ft_calls = 0 # Counter for FK calls (Classic + Quantum cost)
        
        for i in range(self.N):
            self.fitness[i] = self._evaluate_fitness(self.pop[i])
            self.ft_calls += 1 # Initial population cost

        # Global Best tracking
        self.best_idx = np.argmin(self.fitness)
        self.best_cost = self.fitness[self.best_idx]
        self.best_pos = self.pop[self.best_idx].copy()
        self.prev_best_cost = self.best_cost

    def _evaluate_fitness(self, position):
        """Standard fitness function used in the paper"""
        # Check joint limits (Infinite cost if violated)
        for i in range(self.D):
            if abs(position[i]) > self.L[i]:
                return np.inf

        # Compute Forward Kinematics
        p, orient = Cinematica_Direta3(position)

        # Compute errors
        err_orient = distancia(orientacao(orient), self.o2, 3)
        err_pos = distancia(p, self.o, 3)

        # Weighted sum (k1=0.1, k2=1)
        return (0.1 * err_orient) + (1.0 * err_pos)

    def _simulate_quantum_search(self):
        """
        Simulates the cost and result of Quantum Search.
        Returns the index of the 'Leader' particle.
        """
        leader_idx = -1
        
        # --- 1. State Machine Logic (For Search Strategy) ---
        if not self.use_durr_hoyer:
            # Check for precision trigger
            if self.best_cost < self.switch_threshold:
                self.use_durr_hoyer = True
            
            # Check for stagnation trigger (Specific to strategy switching)
            if abs(self.best_cost - self.prev_best_cost) < 1e-6:
                self.stagnation_counter_switch += 1
            else:
                self.stagnation_counter_switch = 0
            
            if self.stagnation_counter_switch >= self.stagnation_limit_switch:
                self.use_durr_hoyer = True

        # --- 2. Quantum Search Simulation ---
        if self.use_durr_hoyer:
            # === Phase 2: Durr-Hoyer (Find Minimum) ===
            # Theoretical cost: ~2.25 * sqrt(N)
            cost_increase = int(2.25 * np.sqrt(self.N))
            self.ft_calls += cost_increase
            
            # Outcome: Finds the absolute best in population
            leader_idx = np.argmin(self.fitness)
            
        else:
            # === Phase 1: Suboptimal Search (Find Better) ===
            # M = number of particles better than current best
            better_indices = np.where(self.fitness < self.best_cost)[0]
            M = len(better_indices)
            
            # Cost calculation: O(sqrt(N/M))
            actual_M = max(1, M)
            cost_increase = int(np.sqrt(self.N / actual_M))
            self.ft_calls += cost_increase

            if M > 0:
                # Grover returns one of the valid solutions uniformly
                leader_idx = np.random.choice(better_indices)
            else:
                # Search failed to find better, return current best
                leader_idx = self.best_idx

        return leader_idx

    def optimize(self):
        """Main evolution loop with Jitter and Restart strategies"""
        generations = 0
        
        # --- Strategy B Parameters: Stagnation Restart ---
        stagnation_restart_counter = 0
        restart_threshold = 15  # Trigger restart if no improvement for 15 gens
        restart_ratio = 0.3     # Restart bottom 30% of population
        
        for g in range(self.max_gen):
            generations = g + 1
            self.prev_best_cost = self.best_cost # Snapshot best at start of gen

            # --- Step 1: Quantum Leader Selection ---
            leader_idx = self._simulate_quantum_search()
            x_leader = self.pop[leader_idx]

            # --- Step 2: Differential Evolution ---
            new_pop = np.zeros_like(self.pop)
            new_fitness = np.zeros_like(self.fitness)

            for i in range(self.N):
                x_i = self.pop[i]

                # === Strategy A: Jittered F (Adaptive Mutation) ===
                # F varies slightly around 0.5 to encourage exploration
                # Range approx: [0.4, 0.8]
                F_jitter = self.F + 0.4 * (np.random.rand() - 0.2)
                
                # Pick r1, r2 distinct from i
                idxs = [idx for idx in range(self.N) if idx != i]
                r1, r2 = np.random.choice(idxs, 2, replace=False)
                
                # Mutation Equation
                v_mutant = x_i + F_jitter * (x_leader - x_i) + \
                           F_jitter * (self.pop[r1] - self.pop[r2])

                # Crossover
                j_rand = np.random.randint(self.D)
                u_trial = np.copy(x_i)
                rand_cr = np.random.rand(self.D)
                
                mask = (rand_cr < self.CR)
                mask[j_rand] = True # Ensure at least one dim changes
                u_trial[mask] = v_mutant[mask]

                # Boundary Handling
                for d in range(self.D):
                    u_trial[d] = max(min(u_trial[d], self.L[d]), -self.L[d])

                # Selection (Greedy)
                cost_trial = self._evaluate_fitness(u_trial)
                self.ft_calls += 1 # Count real FK call

                if cost_trial < self.fitness[i]:
                    new_pop[i] = u_trial
                    new_fitness[i] = cost_trial
                else:
                    new_pop[i] = x_i
                    new_fitness[i] = self.fitness[i]

            # Update Population
            self.pop = new_pop
            self.fitness = new_fitness

            # Update Global Best
            current_best_idx = np.argmin(self.fitness)
            if self.fitness[current_best_idx] < self.best_cost:
                self.best_cost = self.fitness[current_best_idx]
                self.best_idx = current_best_idx
                self.best_pos = self.pop[current_best_idx].copy()
            
            # === Strategy B: Check for Stagnation & Restart ===
            if abs(self.best_cost - self.prev_best_cost) < 1e-6:
                stagnation_restart_counter += 1
            else:
                stagnation_restart_counter = 0 # Reset if we improved
            
            # Trigger Restart
            if stagnation_restart_counter >= restart_threshold:
                # Identify worst particles
                worst_indices = np.argsort(self.fitness)[-int(self.N * restart_ratio):]
                
                for w_idx in worst_indices:
                    # Re-initialize uniformly
                    for d in range(self.D):
                        self.pop[w_idx, d] = random.uniform(-self.L[d], self.L[d])
                    
                    # Re-evaluate (Must pay the FK cost!)
                    self.fitness[w_idx] = self._evaluate_fitness(self.pop[w_idx])
                    self.ft_calls += 1
                
                # Reset counter to avoid continuous restarting
                stagnation_restart_counter = 0 

            # Stopping Criterion
            if self.best_cost <= self.epsilon:
                break

        # Return: [final_error, iterations, total_calls]
        return [self.best_cost, generations, self.ft_calls]


def HA_QG_DE2(o, o2, number, n, L, erro_min, Kmax):
    """Wrapper to match function signature of PSO2, QGPSO2 etc."""
    solver = HA_QG_DE_Solver(o, o2, number, n, L, erro_min, Kmax)
    return solver.optimize()


def HA_QG_DE(posicaod, orientacaod, erro_min, Kmax, N):
    """
    Main entry point called by experiment script.
    """
    # Pre-process inputs
    orientacaod_calc = orientacao(orientacaod)
    numero_particulas = N
    dimensao = getNumberJoints()
    L = getLimits()

    return HA_QG_DE2(posicaod, orientacaod_calc, numero_particulas, dimensao, L, erro_min, Kmax)