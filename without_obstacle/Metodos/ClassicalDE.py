# === Classical Differential Evolution (DE/rand/1/bin) ===
# Baseline for comparison

import random
random.seed(42)
import numpy as np
np.random.seed(42)

from funcoes import distancia, orientacao
from pioneer_7dof import * # 默认使用 7-DoF，如需 15-DoF 请修改此处

class ClassicalDE_Solver:
    def __init__(self, target_pos, target_orient, n_particles, n_dim, limits, erro_min, k_max):
        self.o = target_pos
        self.o2 = target_orient
        self.N = n_particles
        self.D = n_dim
        self.L = limits
        self.epsilon = erro_min
        self.max_gen = k_max

        # Standard DE Parameters
        self.F = 0.5
        self.CR = 0.9

        # Initialization
        self.pop = np.zeros((self.N, self.D))
        for i in range(self.N):
            for j in range(self.D):
                self.pop[i, j] = random.uniform(-self.L[j], self.L[j])
        
        # Initial Evaluation
        self.fitness = np.zeros(self.N)
        self.ft_calls = 0 
        
        for i in range(self.N):
            self.fitness[i] = self._evaluate_fitness(self.pop[i])
            self.ft_calls += 1 

        # Global Best tracking
        self.best_idx = np.argmin(self.fitness)
        self.best_cost = self.fitness[self.best_idx]
        self.prev_best_cost = self.best_cost

    def _evaluate_fitness(self, position):
        """Standard fitness function"""
        # Check limits
        for i in range(self.D):
            if abs(position[i]) > self.L[i]:
                return np.inf

        p, orient = Cinematica_Direta3(position)
        err_orient = distancia(orientacao(orient), self.o2, 3)
        err_pos = distancia(p, self.o, 3)
        return (0.1 * err_orient) + (1.0 * err_pos)

    def optimize(self):
        generations = 0
        
        for g in range(self.max_gen):
            generations = g + 1
            
            new_pop = np.zeros_like(self.pop)
            new_fitness = np.zeros_like(self.fitness)

            for i in range(self.N):
                x_i = self.pop[i]

                # Mutation: DE/rand/1
                # V = Xr1 + F * (Xr2 - Xr3)
                idxs = [idx for idx in range(self.N) if idx != i]
                r1, r2, r3 = np.random.choice(idxs, 3, replace=False)
                
                v_mutant = self.pop[r1] + self.F * (self.pop[r2] - self.pop[r3])

                # Crossover: Binomial
                u_trial = np.copy(x_i)
                j_rand = np.random.randint(self.D)
                rand_cr = np.random.rand(self.D)
                
                mask = (rand_cr < self.CR)
                mask[j_rand] = True
                u_trial[mask] = v_mutant[mask]

                # Boundary Handling
                for d in range(self.D):
                    u_trial[d] = max(min(u_trial[d], self.L[d]), -self.L[d])

                # Selection: Greedy
                cost_trial = self._evaluate_fitness(u_trial)
                self.ft_calls += 1 

                if cost_trial < self.fitness[i]:
                    new_pop[i] = u_trial
                    new_fitness[i] = cost_trial
                else:
                    new_pop[i] = x_i
                    new_fitness[i] = self.fitness[i]

            self.pop = new_pop
            self.fitness = new_fitness

            # Update Global Best
            current_best_idx = np.argmin(self.fitness)
            if self.fitness[current_best_idx] < self.best_cost:
                self.best_cost = self.fitness[current_best_idx]
            
            if self.best_cost <= self.epsilon:
                break

        return [self.best_cost, generations, self.ft_calls]

def ClassicalDE2(o, o2, number, n, L, erro_min, Kmax):
    solver = ClassicalDE_Solver(o, o2, number, n, L, erro_min, Kmax)
    return solver.optimize()

def ClassicalDE(posicaod, orientacaod, erro_min, Kmax, N):
    orientacaod_calc = orientacao(orientacaod)
    numero_particulas = N
    dimensao = getNumberJoints()
    L = getLimits()
    return ClassicalDE2(posicaod, orientacaod_calc, numero_particulas, dimensao, L, erro_min, Kmax)