import gymnasium as gym
import highway_env
import numpy as np

class HighwayEnvWrapper:
    def __init__(self):
        # On utilise le mode DiscreteMetaAction par defaut
        # j'ai pas mis de render pcq ca fait ramer le pc
        self.env = gym.make("highway-v0", render_mode=None)
        self.env.unwrapped.configure({
            "lanes_count": 3,
            "vehicles_count": 15,
            "duration": 40,
            "policy_frequency": 5,
            "action": {
                "type": "DiscreteMetaAction" # 0:gauche, 1:rien, 2:droite, 3:accelere, 4:freine
            },
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 5,
                "features": ["x", "y", "vx", "vy", "heading"],
                "absolute": False,
                "normalize": True, # On normalise sinon les reseaux de neurones ...
                "order": "sorted"
            }
        })
        
        # Calcul dynamique (flemme de le changer a la main a chaque fois)
        vehicles_count = 5
        features_count = 5
        obs_dim = vehicles_count * features_count
        
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = self.env.action_space
        
        # On appelle fonction de recompense perso
        self.reward_fn = RewardFunction()

    def reset(self):
        obs, _ = self.env.reset()
        return obs.flatten() # On met tout a plat pr le reseau

    def step(self, action_id):
        obs, _, terminated, truncated, info = self.env.step(action_id)
        
        # On recup l'objet voiture pr calculer les points
        vehicle = self.env.unwrapped.vehicle
        custom_reward = self.reward_fn.compute(vehicle, action_id, info)
        
        return obs.flatten(), custom_reward, terminated or truncated, info


class RewardFunction:
    def __init__(self, max_speed=30.0, safe_distance=10.0, crash_penalty=-25.0):
        self.max_speed = max_speed
        self.safe_distance = safe_distance
        self.look_ahead = 15.0   #  Il regarde a 15m devant
        self.crash_penalty = crash_penalty

    def compute(self, vehicle, action, info):
        # Si ca crash on met une grosse penalite direct pour que l'agent comprenne que c'est vraiment a eviter 
        if vehicle.crashed:
            return self.crash_penalty
        
        reward = 0.0
        road = vehicle.road
        
        #  plus il roule vite sans mourrir, mieux c'est
        reward += 0.5  # survie de base
        reward += vehicle.speed / self.max_speed * 0.3  # bonus vitesse
        
        # On regarde si ya qq1 devant (sur la meme voie)
        front_vehicle, _ = road.neighbour_vehicles(vehicle)
        front_distance = np.inf
        if front_vehicle is not None:
            front_distance = front_vehicle.position[0] - vehicle.position[0]
        
        # ZONE DANGER : trop pret du véhicule de devant
        if front_distance < self.look_ahead:
            # On penalise mais pas trop violement
            danger_ratio = 1 - (front_distance / self.look_ahead)
            reward -= danger_ratio * 1.0 
            
            #  Faut doubler si on peu (IMPORTANT)
            start, end, lane_id = vehicle.lane_index
            lanes = road.network.graph[start][end]
            lanes_count = len(lanes)
            
            #On check si les cotés sont libres
            left_free = (
                lane_id > 0 and
                road.neighbour_vehicles(vehicle, lane_index=(start, end, lane_id - 1))[0] is None
            )
            right_free = (
                lane_id < lanes_count - 1 and
                road.neighbour_vehicles(vehicle, lane_index=(start, end, lane_id + 1))[0] is None
            )
            
            #Gros bonus si il depasse proprement
            if action == 0 and left_free:   # double a gauche
                reward += 2.5  
            elif action == 2 and right_free:  # double a droite
                reward += 2.0  
            elif action in (0, 2) and not (left_free or right_free):
                reward -= 2.0  # malus si il essaye de changer de file alors que c'est pas libre
            
            #Freiner c'est ok mais c'est pas la meilleure solution, on veut qu'il double
            elif action == 4:  # SLOWER
                reward += 0.4  
            
            #Rester bloqué derriere, on n'en veut pas c'est pour ça qu'il se prend une penalité
            elif action == 1:  # IDLE
                reward -= 0.8  
        
        # VOIE LIBRE : faut appuyer sur le champignon
        else:
            if action == 3:  # FASTER
                reward += 0.5
            elif action == 1:  # il fait rien alors qu'il peut avancer
                reward -= 0.1
        
        return reward