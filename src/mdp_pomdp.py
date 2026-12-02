"""
Módulo de Formalización y Resolución MDP / POMDP para Agentes Almacenadores
en una Microrred Energética Descentralizada (Smart Grid M2M).

Tupla POMDP: <S, A, Z, T, O, R, gamma>
- Estados S: (soc_idx, period_idx, solar_idx, tariff_idx)
    - soc_idx in {0: Crítico/Bajo, 1: Medio-Bajo, 2: Medio-Alto, 3: Alto}
    - period_idx in {0: Madrugada, 1: Mañana, 2: Tarde, 3: Pico Nocturno}
    - solar_idx in {0: Baja, 1: Alta}
    - tariff_idx in {0: Baja, 1: Alta}
    Total estados |S| = 4 * 4 * 2 * 2 = 64
- Acciones A: {0: Comprar/Cargar, 1: Mantener/Reserva, 2: Vender/Descargar}
- Observaciones Z: {0..3} combinación ruidosa de (solar_obs, tariff_obs)
"""

import numpy as np
from typing import Tuple, Dict


class SmartGridPOMDP:
    def __init__(
        self,
        gamma: float = 0.9,
        sensor_noise: float = 0.15,
        degradation_cost: float = 1.8,
        blackout_penalty: float = 18.0,
        reserve_threshold: int = 1,
    ):
        self.gamma = gamma
        self.sensor_noise = np.clip(sensor_noise, 0.0, 0.45)
        self.degradation_cost = degradation_cost
        self.blackout_penalty = blackout_penalty
        self.reserve_threshold = reserve_threshold

        self.n_soc = 4
        self.n_period = 4
        self.n_solar = 2
        self.n_tariff = 2
        self.n_states = self.n_soc * self.n_period * self.n_solar * self.n_tariff
        self.n_actions = 3  # 0: CHARGE/BUY, 1: HOLD, 2: DISCHARGE/SELL
        self.n_obs = 4      # (obs_solar in {0,1}, obs_tariff in {0,1})

        self.T = self._build_transition_matrix()
        self.R = self._build_reward_matrix()
        self.O = self._build_observation_matrix()

        self.V = np.zeros(self.n_states)
        self.Q = np.zeros((self.n_states, self.n_actions))
        self.policy = np.ones(self.n_states, dtype=int)

    def encode_state(self, soc: int, period: int, solar: int, tariff: int) -> int:
        return ((soc * self.n_period + period) * self.n_solar + solar) * self.n_tariff + tariff

    def decode_state(self, s: int) -> Tuple[int, int, int, int]:
        tariff = s % self.n_tariff
        s //= self.n_tariff
        solar = s % self.n_solar
        s //= self.n_solar
        period = s % self.n_period
        soc = s // self.n_period
        return soc, period, solar, tariff

    def encode_obs(self, obs_solar: int, obs_tariff: int) -> int:
        return obs_solar * 2 + obs_tariff

    def _build_transition_matrix(self) -> np.ndarray:
        """Construye T(s, a, s') = P(s' | s, a)."""
        T = np.zeros((self.n_states, self.n_actions, self.n_states))

        # Probabilidad de irradiancia alta según periodo del día
        # 0: Madrugada, 1: Mañana, 2: Tarde, 3: Pico Nocturno
        solar_high_prob = {0: 0.05, 1: 0.75, 2: 0.80, 3: 0.10}
        # Probabilidad de tarifa alta según periodo del día
        tariff_high_prob = {0: 0.15, 1: 0.45, 2: 0.55, 3: 0.90}

        for s in range(self.n_states):
            soc, period, solar, tariff = self.decode_state(s)
            next_period = (period + 1) % self.n_period

            for a in range(self.n_actions):
                # Dinámica estocástica del SoC (con pequeña incertidumbre por eficiencia/pérdidas)
                if a == 0:  # Comprar / Cargar
                    soc_probs = {min(self.n_soc - 1, soc + 1): 0.85, soc: 0.15}
                elif a == 1:  # Mantener
                    soc_probs = {soc: 0.92, max(0, soc - 1): 0.08}
                else:  # Vender / Descargar
                    if soc > 0:
                        soc_probs = {max(0, soc - 1): 0.85, soc: 0.15}
                    else:
                        soc_probs = {0: 1.0}

                p_s_high = solar_high_prob[next_period]
                p_t_high = tariff_high_prob[next_period]

                for next_soc, p_soc in soc_probs.items():
                    for next_solar, p_sol in [(0, 1.0 - p_s_high), (1, p_s_high)]:
                        for next_tariff, p_tar in [(0, 1.0 - p_t_high), (1, p_t_high)]:
                            s_next = self.encode_state(next_soc, next_period, next_solar, next_tariff)
                            T[s, a, s_next] += p_soc * p_sol * p_tar
        return T

    def _build_reward_matrix(self) -> np.ndarray:
        """Construye R(s, a): utilidad económica menos degradación y riesgo de apagón."""
        R = np.zeros((self.n_states, self.n_actions))

        for s in range(self.n_states):
            soc, period, solar, tariff = self.decode_state(s)
            # Precio efectivo en la microrred
            base_price = 4.0 if tariff == 0 else 14.0
            if solar == 1:
                base_price *= 0.75  # Abundancia solar reduce el precio local
            if period == 3:
                base_price *= 1.25  # Pico de tráfico nocturno EV eleva demanda/precio

            for a in range(self.n_actions):
                reward = 0.0
                if a == 0:  # Comprar / Cargar
                    if soc == self.n_soc - 1:
                        reward -= 6.0  # Penalización por intentar cargar batería llena
                    else:
                        reward -= base_price
                        reward -= self.degradation_cost * 0.6
                        # Bonificación por aprovechar excedente solar barato
                        if solar == 1 and tariff == 0:
                            reward += 4.0
                elif a == 1:  # Mantener
                    reward -= 0.3  # Costo leve de mantenimiento/autodescarga
                    # Riesgo de apagón en pico nocturno si no se inyecta energía y tarifa alta
                    if period == 3 and tariff == 1 and solar == 0:
                        reward -= self.blackout_penalty * 0.45
                else:  # Vender / Descargar
                    if soc == 0:
                        reward -= self.blackout_penalty  # Intento de descarga sin carga -> apagón
                    else:
                        reward += base_price * 1.15
                        reward -= self.degradation_cost
                        # Penalización por violar umbral de reserva en horario no pico
                        if soc <= self.reserve_threshold and period != 3:
                            reward -= 5.0
                        # Alta utilidad por evitar apagón en pico nocturno
                        if period == 3 and tariff == 1:
                            reward += 8.0

                R[s, a] = reward
        return R

    def _build_observation_matrix(self) -> np.ndarray:
        """Construye O(s', z) = P(z | s') modelando ruido en sensores climáticos y de mercado."""
        O = np.zeros((self.n_states, self.n_obs))
        eps = self.sensor_noise

        for s in range(self.n_states):
            _, _, solar, tariff = self.decode_state(s)
            for obs_solar in range(2):
                p_sol = (1.0 - eps) if obs_solar == solar else eps
                for obs_tariff in range(2):
                    p_tar = (1.0 - eps) if obs_tariff == tariff else eps
                    z = self.encode_obs(obs_solar, obs_tariff)
                    O[s, z] = p_sol * p_tar
        return O

    def value_iteration(self, tol: float = 1e-6, max_iter: int = 1000) -> Dict[str, float]:
        """Resuelve el MDP subyacente mediante Value Iteration."""
        V = np.zeros(self.n_states)
        iters = 0
        delta = 0.0
        for iters in range(1, max_iter + 1):
            Q = self.R + self.gamma * np.einsum("ijk,k->ij", self.T, V)
            V_new = np.max(Q, axis=1)
            delta = float(np.max(np.abs(V_new - V)))
            V = V_new
            if delta < tol:
                break

        self.V = V
        self.Q = self.R + self.gamma * np.einsum("ijk,k->ij", self.T, self.V)
        self.policy = np.argmax(self.Q, axis=1)
        return {"iterations": iters, "delta": delta, "mean_V": float(np.mean(self.V))}

    def policy_iteration(self, max_iter: int = 200) -> Dict[str, float]:
        """Resuelve el MDP subyacente mediante Policy Iteration (alternativa exacta)."""
        policy = np.ones(self.n_states, dtype=int)
        I = np.eye(self.n_states)
        iters = 0
        for iters in range(1, max_iter + 1):
            T_pi = self.T[np.arange(self.n_states), policy, :]
            R_pi = self.R[np.arange(self.n_states), policy]
            V = np.linalg.solve(I - self.gamma * T_pi, R_pi)

            Q = self.R + self.gamma * np.einsum("ijk,k->ij", self.T, V)
            new_policy = np.argmax(Q, axis=1)
            if np.array_equal(new_policy, policy):
                self.V = V
                self.Q = Q
                self.policy = new_policy
                break
            policy = new_policy
        return {"iterations": iters, "mean_V": float(np.mean(self.V))}

    def initial_belief(self, soc: int, period: int) -> np.ndarray:
        """Distribución de creencia inicial b_0 conociendo SoC interno y periodo."""
        b = np.zeros(self.n_states)
        for solar in range(2):
            for tariff in range(2):
                s = self.encode_state(soc, period, solar, tariff)
                b[s] = 0.25
        return b

    def update_belief(
        self, belief: np.ndarray, action: int, obs: int, known_soc: int, known_period: int
    ) -> np.ndarray:
        """
        Actualizacion bayesiana de la creencia b_t(s'):
            b'(s') = eta * O(z | s') * sum_s T(s' | s, a) * b(s)

        El SoC y el periodo son observables exactamente, por lo que la creencia
        solo es incierta sobre (solar, tarifa). La prediccion T(s'|s,a) se
        marginaliza sobre (solar, tarifa) y se ubica en el SoC y periodo
        conocidos antes de aplicar la verosimilitud O(z|s'). Asi la observacion
        se usa en cada paso horario, aunque el modelo avance por periodos.
        """
        pred = belief @ self.T[:, action, :]
        prior = pred.reshape(self.n_soc, self.n_period, self.n_solar, self.n_tariff).sum(axis=(0, 1))

        new_belief = np.zeros(self.n_states)
        for solar in range(self.n_solar):
            for tariff in range(self.n_tariff):
                s = self.encode_state(known_soc, known_period, solar, tariff)
                new_belief[s] = prior[solar, tariff] * self.O[s, obs]

        total = np.sum(new_belief)
        if total <= 1e-12:
            # Fallback seguro: uniforme sobre los estados compatibles
            for solar in range(self.n_solar):
                for tariff in range(self.n_tariff):
                    new_belief[self.encode_state(known_soc, known_period, solar, tariff)] = 1.0
            return new_belief / np.sum(new_belief)
        return new_belief / total

    def select_action_qmdp(self, belief: np.ndarray) -> int:
        """Selecciona acción óptima bajo incertidumbre usando aproximación QMDP."""
        expected_q = belief @ self.Q
        return int(np.argmax(expected_q))

    @staticmethod
    def belief_entropy(belief: np.ndarray) -> float:
        """Calcula la entropía de Shannon H(b_t) en bits."""
        p = belief[belief > 1e-12]
        return float(-np.sum(p * np.log2(p)))
