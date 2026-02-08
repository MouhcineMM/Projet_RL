import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
from collections import deque

# =========================
# Le reseau (le truc qui reflechit)
# =========================
class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        # 2 couches de 128, ca devrait largement suffire pour ce qu'on fait
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim) 
        )

    def forward(self, x):
        return self.net(x)


# =========================
# Le buffer de replay (le stockage des souvenirs)
# =========================
class ReplayBuffer:
    def __init__(self, capacity=100_000):
        # On utilise une deque pour que ca vire les vieux trucs tout seul
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size):
        # On chope un echantillon au pif ds le buffer
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # On transforme en tenseurs pr pas que torch rale
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.int64),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


# =========================
# L'agent DQN (le boss)
# =========================
class DQNAgent:
    def __init__(self, obs_dim, action_dim):
        self.q_net = QNetwork(obs_dim, action_dim)
        # Reseau target pr stabiliser, classique
        self.target_net = QNetwork(obs_dim, action_dim)

        # On synchro les deux au debut
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval() # On l'entraine pas celui-la

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=1e-3)
        self.buffer = ReplayBuffer()

        # Hyper-parametres (regles un peu au pif au debut)
        self.gamma = 0.99                 
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        
        # On baisse epsilon a chaque fois pour qu'il explore moins
        self.epsilon_decay = 0.995        
        
        self.action_dim = action_dim

        # SmoothL1 c'est plus stable que MSE
        self.loss_fn = nn.SmoothL1Loss()  

    def act(self, state):
        # Strategie epsilon-greedy
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1) # Action au hasard

        # Sinon on demande au reseau ce qu'il en pense
        state_t = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return torch.argmax(self.q_net(state_t)).item()

    def learn(self, batch_size=64):
        # On attend d'avoir assez de data ds le buffer
        if len(self.buffer) < batch_size:
            return 0.0  

        states, actions, rewards, next_states, dones = self.buffer.sample(batch_size)

        # On recup les Q-valeurs qu'on a mtn
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze()

        # On calcul la cible avec le reseau target (plus stable)
        with torch.no_grad():
            next_q = self.target_net(next_states).max(1)[0]
            target = rewards + self.gamma * next_q * (1 - dones)

        # Calcul de la perte
        loss = self.loss_fn(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()

        # Clip les gradients pour pas que ca parte en ville
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)

        self.optimizer.step()
        
        return loss.item() 

    def update_target(self):
        # On copie les poids du reseau principal ds le target
        self.target_net.load_state_dict(self.q_net.state_dict())
    
    def decay_epsilon(self):
        # On reduit epsilon doucement
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)