import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from environment import HighwayEnvWrapper
from agent import DQNAgent
 
def evaluate(agent, env, episodes=30):
    
    rewards = []
    collision_episodes = 0
    durations = []
    episode_details = []  # on garde tout pour faire des courbes apres

    # On coupe l'explo pour voir ce qu'il sait vraiment faire
    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for ep in range(episodes):
        state = env.reset()
        done = False
        ep_reward = 0
        steps = 0
        episode_crashed = False
        actions_taken = []  # historique des touches pressees

        while not done:
            action_id = agent.act(state)
            actions_taken.append(action_id)
            
            # La reward custom est deja dans le step du wrapper
            next_state, reward, done, info = env.step(action_id)
            
            ep_reward += reward
            state = next_state
            steps += 1

            # On verifie si il s'est pris un crash
            if env.env.unwrapped.vehicle.crashed:
                episode_crashed = True
                break

        if episode_crashed:
            collision_episodes += 1

        rewards.append(ep_reward)
        durations.append(steps)
        
        # on sauvegarde les infos de l'ep pour l'analyse
        episode_details.append({
            'episode': ep,
            'reward': ep_reward,
            'duration': steps,
            'crashed': episode_crashed,
            'actions': actions_taken
        })

    # On remet epsilon comme avant sinon l'entrainement est mort
    agent.epsilon = old_epsilon

    # On renvoie un dico avec toutes les stats
    return {
        "reward_mean": np.mean(rewards),
        "reward_std": np.std(rewards),
        "reward_min": np.min(rewards),
        "reward_max": np.max(rewards),
        "collision_rate": collision_episodes / episodes, 
        "mean_duration": np.mean(durations),
        "duration_std": np.std(durations),
        "all_rewards": rewards,  
        "all_durations": durations,
        "episode_details": episode_details
    }

import numpy as np
import matplotlib.pyplot as plt


    # =========================
    # Généré par l'ia pour faire les graphiques avec les stats.
    # =========================

def moyenne_mobile(x, fenetre=10):
    if len(x) < fenetre:
        return None
    return np.convolve(x, np.ones(fenetre) / fenetre, mode="valid")


# ---------- GRAPHIQUES UNITAIRES ----------

def tracer_recompenses(ax, recompenses, moyenne, ecart_type):
    episodes = np.arange(len(recompenses))
    ax.plot(episodes, recompenses, alpha=0.6, label="Récompense")

    mm = moyenne_mobile(recompenses)
    if mm is not None:
        ax.plot(episodes[len(episodes) - len(mm):], mm, linewidth=2, label="Moyenne mobile")

    ax.axhline(moyenne, linestyle="--", label="Moyenne")
    ax.fill_between(episodes, moyenne - ecart_type, moyenne + ecart_type, alpha=0.2)

    ax.set(
        title="Récompense par épisode",
        xlabel="Épisode",
        ylabel="Récompense"
    )
    ax.legend()
    ax.grid(alpha=0.3)


def tracer_durees(ax, durees, moyenne):
    episodes = np.arange(len(durees))
    ax.plot(episodes, durees, alpha=0.6, label="Durée")

    mm = moyenne_mobile(durees)
    if mm is not None:
        ax.plot(episodes[len(episodes) - len(mm):], mm, linewidth=2, label="Moyenne mobile")

    ax.axhline(moyenne, linestyle="--", label="Moyenne")

    ax.set(
        title="Durée des épisodes",
        xlabel="Épisode",
        ylabel="Nombre de pas"
    )
    ax.legend()
    ax.grid(alpha=0.3)


def tracer_histogramme(ax, data, moyenne, titre, xlabel):
    ax.hist(data, bins=20, alpha=0.7)
    ax.axvline(moyenne, linestyle="--", label="Moyenne")

    ax.set(
        title=titre,
        xlabel=xlabel,
        ylabel="Fréquence"
    )
    ax.legend()
    ax.grid(axis="y", alpha=0.3)


def tracer_actions(ax, details_episodes):
    noms_actions = ["Gauche", "IDLE", "Droite", "Accélérer", "Freiner"]
    compte_actions = np.zeros(len(noms_actions), dtype=int)

    for ep in details_episodes:
        for action in ep["actions"]:
            compte_actions[action] += 1

    ax.bar(noms_actions, compte_actions)

    ax.set(
        title="Répartition des actions",
        ylabel="Fréquence"
    )
    ax.grid(axis="y", alpha=0.3)


def tracer_collisions(ax, taux_collision):
    ax.pie(
        [1 - taux_collision, taux_collision],
        labels=["Succès", "Collision"],
        autopct="%1.1f%%",
        startangle=90
    )
    ax.set_title("Taux de collision")


# ---------- FONCTION PRINCIPALE ----------

def plot_evaluation_results(results, save_path="evaluation_results.png"):
    plt.style.use("seaborn-v0_8")

    # Réduction globale des tailles de texte
    plt.rcParams.update({
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig, axs = plt.subplots(3, 2, figsize=(11, 9))
    axs = axs.flatten()

    tracer_recompenses(
        axs[0],
        results["all_rewards"],
        results["reward_mean"],
        results["reward_std"]
    )

    tracer_histogramme(
        axs[1],
        results["all_rewards"],
        results["reward_mean"],
        "Distribution des récompenses",
        "Récompense"
    )

    tracer_durees(
        axs[2],
        results["all_durations"],
        results["mean_duration"]
    )

    tracer_histogramme(
        axs[3],
        results["all_durations"],
        results["mean_duration"],
        "Distribution des durées",
        "Nombre de pas"
    )

    tracer_actions(axs[4], results["episode_details"])
    tracer_collisions(axs[5], results["collision_rate"])

    # Nettoyage des labels redondants
    for ax in axs:
        ax.label_outer()

    fig.suptitle("Évaluation du DQN – Environnement Highway", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=300)
    plt.show()




def watch_simulation(agent, episodes=5):
    """Visualisation en temps réel avec render_mode='human'"""
    temp_env_config = {
        "lanes_count": 3,
        "vehicles_count": 15,
        "duration": 40,
        "policy_frequency": 5,
        "action": {"type": "DiscreteMetaAction"},
        "observation": {
            "type": "Kinematics",
            "vehicles_count": 5,
            "features": ["x", "y", "vx", "vy", "heading"],
            "absolute": False,
            "normalize": True,
            "order": "sorted"
        }
    }

    # Mode rendu "human" pour affichage
    env = gym.make("highway-v0", render_mode="human", config=temp_env_config)

    old_epsilon = agent.epsilon
    agent.epsilon = 0.0

    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        steps = 0
        print(f"\n--- Simulation en direct : épisode {ep+1} ---")

        while not done:
            state = obs.flatten()
            action_id = agent.act(state)
            obs, reward, terminated, truncated, info = env.step(action_id)
            done = terminated or truncated
            steps += 1

        print(f"Épisode {ep+1} terminé en {steps} steps.")

    env.close()
    agent.epsilon = old_epsilon

 
if __name__ == "__main__":
    # 1. Initialisation de l'agent
    agent = DQNAgent(obs_dim=25, action_dim=5)
   
    # 2. Chargement du modèle entraîné (indispensable pour les stats !)
    try:
        agent.q_net.load_state_dict(torch.load("v0_highway_dqn.pth"))
        print("✅ Modèle chargé avec succès.")
    except FileNotFoundError:
        print("⚠️  Attention : v0_highway_dqn.pth non trouvé. Test sur un agent non entraîné.")
 
    env_wrapper = HighwayEnvWrapper()
   
    # 3. Calcul des statistiques (sans affichage visuel pour aller vite)
    print("\n" + "="*60)
    print("📊 Calcul des statistiques sur 100 épisodes...")
    print("="*60)
    
    results = evaluate(agent, env_wrapper, episodes=1000)
   
    print("\n" + "="*60)
    print("--- Résultats de l'Évaluation (V0) ---")
    print("="*60)
    print(f"🏆 Score moyen          : {results['reward_mean']:.2f} ± {results['reward_std']:.2f}")
    print(f"📈 Score maximum        : {results['reward_max']:.2f}")
    print(f"📉 Score minimum        : {results['reward_min']:.2f}")
    print(f"⏱️  Durée moyenne trajet : {results['mean_duration']:.1f} ± {results['duration_std']:.1f} steps")
    print(f"💥 Taux de collision    : {results['collision_rate'] * 100:.1f}%")
    print(f"✅ Taux de réussite     : {(1 - results['collision_rate']) * 100:.1f}%")
    print("="*60)
   
    # 4. Génération des graphiques
    print("\n📊 Génération des graphiques pour présentation...")
    plot_evaluation_results(results)
    
    # 5. Lancement de l'interface visuelle (optionnel)
    user_input = input("\n🎮 Lancer la visualisation interactive ? (o/n) : ")
    if user_input.lower() == 'o':
        watch_simulation(agent, episodes=20)