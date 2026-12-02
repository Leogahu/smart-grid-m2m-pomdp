"""
Simulador del Entorno Estocástico de la Microrred Energética (Smart Grid M2M).
Integra variables externas (irradiancia solar, viento, demanda de tráfico EV, tarifas dinámicas)
y coordina los ciclos horarios de los agentes heterogéneos.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.mdp_pomdp import SmartGridPOMDP
from src.agents import (
    GeneratorAgent,
    StorageAgent,
    ChargingStationAgent,
    EVFleetAgent,
    DecentralizedDoubleAuction,
)


class SmartGridEnvironment:
    def __init__(
        self,
        mode: str = "pomdp",
        gamma: float = 0.9,
        sensor_noise: float = 0.15,
        grid_import_limit_kw: float = 45.0,
        seed: int = 42,
    ):
        self.mode = mode
        self.gamma = gamma
        self.sensor_noise = sensor_noise
        self.grid_import_limit_kw = grid_import_limit_kw
        self.rng = np.random.default_rng(seed)

        # Resolver modelo de planificación secuencial
        self.pomdp_model = SmartGridPOMDP(gamma=gamma, sensor_noise=sensor_noise)
        self.solver_info = self.pomdp_model.value_iteration()

        # Instanciar flota heterogénea de agentes
        self.generators = [
            GeneratorAgent("Solar_Plant_A", capacity_kw=75.0, gen_type="solar"),
            GeneratorAgent("Wind_Turbine_B", capacity_kw=30.0, gen_type="wind"),
        ]
        self.storages = [
            StorageAgent("Battery_Bank_1", capacity_kwh=120.0, max_rate_kw=35.0, mode=mode, pomdp_model=self.pomdp_model),
            StorageAgent("Battery_Bank_2", capacity_kwh=100.0, max_rate_kw=30.0, mode=mode, pomdp_model=self.pomdp_model),
        ]
        self.ev_fleets = [
            EVFleetAgent("EV_Fleet_North", fleet_size=14),
            EVFleetAgent("EV_Fleet_South", fleet_size=12),
        ]
        self.stations = [
            ChargingStationAgent("FastCharge_Hub_1", max_power_kw=70.0),
            ChargingStationAgent("FastCharge_Hub_2", max_power_kw=65.0),
        ]

        self.hour = 0
        self.history: List[Dict[str, Any]] = []

    @staticmethod
    def hour_to_period(hour: int) -> int:
        h = hour % 24
        if 0 <= h < 6:
            return 0  # Madrugada
        elif 6 <= h < 12:
            return 1  # Mañana
        elif 12 <= h < 18:
            return 2  # Tarde
        return 3      # Pico Nocturno

    def _sample_external_variables(self, hour: int) -> Dict[str, float]:
        h = hour % 24
        # Irradiancia solar diurna con nubosidad estocástica
        if 6 <= h <= 18:
            base_irr = np.sin(np.pi * (h - 6) / 12.0)
            cloud_factor = self.rng.choice([0.35, 0.75, 1.0], p=[0.20, 0.35, 0.45])
            irradiance = float(np.clip(base_irr * cloud_factor, 0.0, 1.0))
        else:
            irradiance = 0.0

        # Factor de viento
        wind_factor = float(np.clip(self.rng.normal(0.45, 0.18), 0.10, 0.95))

        # Multiplicador de tráfico EV
        traffic_mult = float(np.clip(self.rng.normal(1.0, 0.15), 0.7, 1.45))

        # Tarifa dinámica de la red externa ($/kWh)
        if 18 <= h <= 22:
            tariff = float(self.rng.uniform(0.32, 0.45))  # Tarifa pico alta
        elif 7 <= h <= 17:
            tariff = float(self.rng.uniform(0.16, 0.26))  # Tarifa intermedia
        else:
            tariff = float(self.rng.uniform(0.08, 0.13))  # Tarifa valle baja

        return {
            "irradiance": irradiance,
            "wind_factor": wind_factor,
            "traffic_mult": traffic_mult,
            "grid_tariff": tariff,
        }

    def step(self) -> Dict[str, Any]:
        h = self.hour % 24
        period = self.hour_to_period(self.hour)
        ext = self._sample_external_variables(self.hour)

        # 1. Generación renovable
        total_gen = sum(
            g.step_generate(h, ext["irradiance"], ext["wind_factor"], self.rng)
            for g in self.generators
        )

        # 2. Demanda de flotas EV y agregación en estaciones de carga
        ev_dems = [ev.step_demand(h, ext["traffic_mult"], self.rng) for ev in self.ev_fleets]
        st_dems = [
            self.stations[0].aggregate_demand([ev_dems[0]]),
            self.stations[1].aggregate_demand([ev_dems[1]]),
        ]
        total_ev_demand = sum(st_dems)

        # 3. Estados binarios reales y observaciones ruidosas para los agentes almacenadores
        true_solar_bin = 1 if ext["irradiance"] >= 0.35 else 0
        true_tariff_bin = 1 if ext["grid_tariff"] >= 0.25 else 0

        obs_solar_bin = true_solar_bin if self.rng.random() > self.sensor_noise else (1 - true_solar_bin)
        obs_tariff_bin = true_tariff_bin if self.rng.random() > self.sensor_noise else (1 - true_tariff_bin)

        # 4. Construcción del libro de órdenes descentralizado (M2M)
        orders = [g.create_order() for g in self.generators]
        orders.extend([st.create_order(ext["grid_tariff"]) for st in self.stations])

        storage_actions = {}
        entropies = []
        for bat in self.storages:
            act, ent = bat.decide_action(period, true_solar_bin, true_tariff_bin, obs_solar_bin, obs_tariff_bin)
            storage_actions[bat.agent_id] = act
            entropies.append(ent)
            order = bat.create_order(act, ext["grid_tariff"])
            if order.order_type != "HOLD":
                orders.append(order)

        # 5. Subasta Doble Descentralizada
        transactions, m2m_price, unmet_bids = DecentralizedDoubleAuction.clear_market(orders)

        # Actualizar estado físico de baterías según transacciones cerradas
        bat_net_flow = {b.agent_id: 0.0 for b in self.storages}
        m2m_volume = 0.0
        for tx in transactions:
            m2m_volume += tx.quantity_kwh
            if tx.buyer_id in bat_net_flow:
                bat_net_flow[tx.buyer_id] += tx.quantity_kwh
                next(b for b in self.storages if b.agent_id == tx.buyer_id).apply_energy_delta(
                    tx.quantity_kwh, tx.clearing_price
                )
            if tx.seller_id in bat_net_flow:
                bat_net_flow[tx.seller_id] -= tx.quantity_kwh
                next(b for b in self.storages if b.agent_id == tx.seller_id).apply_energy_delta(
                    -tx.quantity_kwh, tx.clearing_price
                )

        # Si una batería decidió comprar (cargar) y no se cubrió localmente, puede comprar de la red externa si tarifa es baja
        grid_import_batteries = 0.0
        for bat in self.storages:
            rem = unmet_bids.get(bat.agent_id, 0.0)
            if rem > 0 and ext["grid_tariff"] <= 0.22:
                bat.apply_energy_delta(rem, ext["grid_tariff"])
                bat_net_flow[bat.agent_id] += rem
                grid_import_batteries += rem

        # 6. Déficit de estaciones de carga -> Red Externa o Apagón Local
        unmet_ev_demand = sum(unmet_bids.get(st.agent_id, 0.0) for st in self.stations)
        available_grid_for_ev = max(0.0, self.grid_import_limit_kw - grid_import_batteries)
        grid_import_ev = min(unmet_ev_demand, available_grid_for_ev)
        blackout_kwh = max(0.0, unmet_ev_demand - grid_import_ev)

        # 7. Cálculo de costos operativos y utilidad del sistema
        m2m_cost = sum(tx.quantity_kwh * tx.clearing_price for tx in transactions)
        grid_cost = (grid_import_ev + grid_import_batteries) * ext["grid_tariff"]
        degradation_penalty = sum(abs(v) * 0.03 for v in bat_net_flow.values())
        blackout_cost = blackout_kwh * 1.80  # Costo social/penalización por apagón local
        total_operating_cost = grid_cost + degradation_penalty + blackout_cost

        # Utilidad neta del sistema (energía servida valorada menos costos operativos)
        served_ev_kwh = total_ev_demand - blackout_kwh
        system_utility = served_ev_kwh * 0.40 - total_operating_cost

        avg_soc = float(np.mean([b.get_soc_ratio() * 100.0 for b in self.storages]))
        total_degradation = float(sum(b.degradation_cycles for b in self.storages))
        avg_entropy = float(np.mean(entropies)) if entropies else 0.0

        step_record = {
            "step": self.hour,
            "hour_of_day": h,
            "period": period,
            "irradiance": round(ext["irradiance"], 3),
            "grid_tariff": round(ext["grid_tariff"], 3),
            "m2m_price": round(m2m_price if m2m_price > 0 else ext["grid_tariff"], 3),
            "renewable_gen_kwh": round(total_gen, 2),
            "ev_demand_kwh": round(total_ev_demand, 2),
            "m2m_traded_kwh": round(m2m_volume, 2),
            "battery_net_kwh": round(sum(bat_net_flow.values()), 2),
            "grid_import_kwh": round(grid_import_ev + grid_import_batteries, 2),
            "blackout_kwh": round(blackout_kwh, 2),
            "avg_soc_pct": round(avg_soc, 2),
            "total_degradation_cycles": round(total_degradation, 4),
            "belief_entropy_bits": round(avg_entropy, 4),
            "operating_cost_usd": round(total_operating_cost, 2),
            "system_utility": round(system_utility, 2),
            "num_transactions": len(transactions),
            "battery_actions": str(storage_actions),
        }

        self.history.append(step_record)
        self.hour += 1
        return step_record

    def run_episode(self, n_hours: int = 24) -> pd.DataFrame:
        for _ in range(n_hours):
            self.step()
        return pd.DataFrame(self.history)
