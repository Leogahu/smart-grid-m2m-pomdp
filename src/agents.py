"""
Definición de Agentes Heterogéneos y Protocolo de Subasta Descentralizada M2M
(Arquitectura VOWELS / AEIO).

Roles:
1. GeneratorAgent: Plantas solares y eólicas con generación estocástica.
2. StorageAgent: Bancos de baterías con decisión secuencial (Reactiva, MDP o QMDP/POMDP).
3. ChargingStationAgent: Estaciones de carga rápida que agregan demanda de flotas EV.
4. EVFleetAgent: Flotas de vehículos eléctricos con demanda pico estocástica.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from src.mdp_pomdp import SmartGridPOMDP


@dataclass
class Order:
    agent_id: str
    role: str
    order_type: str  # "BID" (compra) o "ASK" (venta)
    quantity_kwh: float
    price_per_kwh: float


@dataclass
class Transaction:
    buyer_id: str
    seller_id: str
    quantity_kwh: float
    clearing_price: float


class GeneratorAgent:
    """Agente Generador (Solar / Eólico)."""

    def __init__(self, agent_id: str, capacity_kw: float, gen_type: str = "solar"):
        self.agent_id = agent_id
        self.capacity_kw = capacity_kw
        self.gen_type = gen_type
        self.last_generation = 0.0

    def step_generate(self, hour: int, irradiance: float, wind_factor: float, rng: np.random.Generator) -> float:
        if self.gen_type == "solar":
            # Irradiancia normalizada [0, 1] con fluctuación climática
            gen = self.capacity_kw * irradiance * rng.uniform(0.88, 1.08)
        else:
            # Eólica con variabilidad continua
            gen = self.capacity_kw * wind_factor * rng.uniform(0.80, 1.15)
        self.last_generation = float(np.clip(gen, 0.0, self.capacity_kw))
        return self.last_generation

    def create_order(self, marginal_cost: float = 0.06) -> Order:
        return Order(
            agent_id=self.agent_id,
            role="Generator",
            order_type="ASK",
            quantity_kwh=self.last_generation,
            price_per_kwh=marginal_cost,
        )


class EVFleetAgent:
    """Agente de Flota de Vehículos Eléctricos."""

    def __init__(self, agent_id: str, fleet_size: int):
        self.agent_id = agent_id
        self.fleet_size = fleet_size
        self.current_demand = 0.0

    def step_demand(self, hour: int, traffic_multiplier: float, rng: np.random.Generator) -> float:
        # Demanda pico entre 17:00 y 22:00, y un pico secundario a las 08:00-10:00
        if 17 <= hour <= 22:
            base = 4.5
        elif 7 <= hour <= 10:
            base = 2.6
        elif 11 <= hour <= 16:
            base = 1.8
        else:
            base = 1.1
        demand = self.fleet_size * base * traffic_multiplier * rng.uniform(0.85, 1.20)
        self.current_demand = float(max(0.0, demand))
        return self.current_demand


class ChargingStationAgent:
    """Agente Estación de Carga Rápida: intermedia demanda EV en el mercado M2M."""

    def __init__(self, agent_id: str, max_power_kw: float):
        self.agent_id = agent_id
        self.max_power_kw = max_power_kw
        self.requested_kwh = 0.0

    def aggregate_demand(self, ev_demands: List[float]) -> float:
        total = sum(ev_demands)
        self.requested_kwh = float(min(total, self.max_power_kw))
        return self.requested_kwh

    def create_order(self, grid_tariff: float) -> Order:
        # Dispuesta a pagar hasta 95% de la tarifa de red externa para preferir energía local
        willingness = grid_tariff * 0.96
        return Order(
            agent_id=self.agent_id,
            role="ChargingStation",
            order_type="BID",
            quantity_kwh=self.requested_kwh,
            price_per_kwh=willingness,
        )


class StorageAgent:
    """
    Agente Almacenador (Banco de Baterías) basado en Utilidad.
    Soporta 3 modos de decisión:
    - 'reactive': política heurística simple (sin planificación).
    - 'mdp': política óptima con observabilidad total (Value Iteration).
    - 'pomdp': política QMDP con actualización bayesiana de creencias bajo ruido.
    """

    def __init__(
        self,
        agent_id: str,
        capacity_kwh: float = 120.0,
        max_rate_kw: float = 35.0,
        efficiency: float = 0.92,
        mode: str = "pomdp",
        pomdp_model: SmartGridPOMDP = None,
    ):
        self.agent_id = agent_id
        self.capacity_kwh = capacity_kwh
        self.max_rate_kw = max_rate_kw
        self.efficiency = efficiency
        self.mode = mode
        self.model = pomdp_model

        self.soc_kwh = capacity_kwh * 0.50
        self.degradation_cycles = 0.0
        self.cumulative_profit = 0.0
        self.last_action = 1
        self.belief = None
        if self.model is not None:
            self.belief = self.model.initial_belief(self.get_soc_level(), 0)

    def get_soc_ratio(self) -> float:
        return self.soc_kwh / self.capacity_kwh

    def get_soc_level(self) -> int:
        ratio = self.get_soc_ratio()
        if ratio < 0.25:
            return 0
        elif ratio < 0.50:
            return 1
        elif ratio < 0.75:
            return 2
        return 3

    def decide_action(
        self,
        period: int,
        true_solar_bin: int,
        true_tariff_bin: int,
        obs_solar_bin: int,
        obs_tariff_bin: int,
    ) -> Tuple[int, float]:
        """Devuelve (accion, entropia_creencia). Acciones: 0=Cargar, 1=Mantener, 2=Descargar."""
        soc_level = self.get_soc_level()

        if self.mode == "reactive":
            # Heurística miope: si SoC < 40% compra; si SoC > 65% vende; sino mantiene
            ratio = self.get_soc_ratio()
            if ratio < 0.40:
                action = 0
            elif ratio > 0.65:
                action = 2
            else:
                action = 1
            self.last_action = action
            return action, 0.0

        elif self.mode == "mdp":
            # Observabilidad total del estado verdadero
            s = self.model.encode_state(soc_level, period, true_solar_bin, true_tariff_bin)
            action = int(self.model.policy[s])
            self.last_action = action
            return action, 0.0

        else:  # "pomdp" (QMDP con actualización bayesiana)
            obs = self.model.encode_obs(obs_solar_bin, obs_tariff_bin)
            self.belief = self.model.update_belief(
                self.belief, self.last_action, obs, soc_level, period
            )
            action = self.model.select_action_qmdp(self.belief)
            entropy = self.model.belief_entropy(self.belief)
            self.last_action = action
            return action, entropy

    def create_order(self, action: int, grid_tariff: float) -> Order:
        if action == 0:  # Comprar / Cargar
            space = max(0.0, self.capacity_kwh - self.soc_kwh)
            qty = min(self.max_rate_kw, space)
            # Oferta estratégica: más agresiva si tarifa es baja
            bid_price = grid_tariff * 0.90
            return Order(self.agent_id, "Storage", "BID", qty, bid_price)
        elif action == 2:  # Vender / Descargar
            available = max(0.0, self.soc_kwh - self.capacity_kwh * 0.08)
            qty = min(self.max_rate_kw, available)
            # Precio de reserva competitivo para desplazar red externa cara
            ask_price = max(0.08, grid_tariff * 0.65)
            return Order(self.agent_id, "Storage", "ASK", qty, ask_price)
        return Order(self.agent_id, "Storage", "HOLD", 0.0, 0.0)

    def apply_energy_delta(self, energy_kwh: float, unit_price: float):
        """
        energy_kwh > 0: batería compró energía (carga)
        energy_kwh < 0: batería vendió energía (descarga)
        """
        if energy_kwh > 0:
            stored = min(self.capacity_kwh - self.soc_kwh, energy_kwh * self.efficiency)
            self.soc_kwh += stored
            self.degradation_cycles += abs(energy_kwh) / (2.0 * self.capacity_kwh)
            self.cumulative_profit -= energy_kwh * unit_price
        elif energy_kwh < 0:
            discharged = min(self.soc_kwh, abs(energy_kwh) / self.efficiency)
            self.soc_kwh -= discharged
            self.degradation_cycles += abs(energy_kwh) / (2.0 * self.capacity_kwh)
            self.cumulative_profit += abs(energy_kwh) * unit_price


class DecentralizedDoubleAuction:
    """
    Mecanismo de Subasta Doble Descentralizada (M2M Market Clearing) sin autoridad central.
    Empareja ofertas ASK (menor a mayor precio) con BID (mayor a menor precio).
    """

    @staticmethod
    def clear_market(orders: List[Order]) -> Tuple[List[Transaction], float, Dict[str, float]]:
        bids = [Order(o.agent_id, o.role, o.order_type, o.quantity_kwh, o.price_per_kwh)
                for o in orders if o.order_type == "BID" and o.quantity_kwh > 1e-6]
        asks = [Order(o.agent_id, o.role, o.order_type, o.quantity_kwh, o.price_per_kwh)
                for o in orders if o.order_type == "ASK" and o.quantity_kwh > 1e-6]

        # Ordenar por mérito económico
        bids.sort(key=lambda x: x.price_per_kwh, reverse=True)
        asks.sort(key=lambda x: x.price_per_kwh)

        transactions: List[Transaction] = []
        i, j = 0, 0
        clearing_prices = []

        while i < len(bids) and j < len(asks):
            bid = bids[i]
            ask = asks[j]
            if bid.price_per_kwh >= ask.price_per_kwh:
                qty = min(bid.quantity_kwh, ask.quantity_kwh)
                price = 0.5 * (bid.price_per_kwh + ask.price_per_kwh)
                transactions.append(Transaction(bid.agent_id, ask.agent_id, qty, price))
                clearing_prices.append(price)
                bid.quantity_kwh -= qty
                ask.quantity_kwh -= qty
                if bid.quantity_kwh <= 1e-6:
                    i += 1
                if ask.quantity_kwh <= 1e-6:
                    j += 1
            else:
                break

        avg_price = float(np.mean(clearing_prices)) if clearing_prices else 0.0
        unmet_bids = {b.agent_id: b.quantity_kwh for b in bids if b.quantity_kwh > 1e-6}
        return transactions, avg_price, unmet_bids
