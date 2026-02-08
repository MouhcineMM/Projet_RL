import torch
from environment import HighwayEnvWrapper
from agent import DQNAgent


def main():
    # =========================
    # Environnement & agent
    # =========================
    env = HighwayEnvWrapper()  # reward_fn déjà intégré dans l'env
    agent = DQNAgent(obs_dim=25, action_dim=5)

    # =========================
    # Hyperparamètres
    # =========================
    episodes = 500
    batch_size = 64
    learning_starts = 1000        #  réduit de 2000 à 1000
    target_update_freq = 2000     #  augmenté de 1000 à 2000 pour plus de stabilité

    total_steps = 0
    current_loss = 0.0  #  pour logging

    print("🚗 Lancement de l'entraînement DQN Highway")
    print(f"Episodes: {episodes}, Learning starts: {learning_starts}, Target update: {target_update_freq}")

    # =========================
    # Boucle d'entraînement
    # =========================
    for ep in range(episodes):
        state = env.reset()
        total_reward = 0.0
        done = False
        episode_steps = 0
        crashed = False

        while not done:
            total_steps += 1
            episode_steps += 1

            # Action
            action_id = agent.act(state)

            # Step environnement
            #  Plus besoin de recalculer le reward, il est déjà custom
            next_state, reward, done, info = env.step(action_id)

            #  Détection du crash pour logging
            if env.env.unwrapped.vehicle.crashed:
                crashed = True

            # Replay buffer
            agent.buffer.push((state, action_id, reward, next_state, done))

            # Learning
            if total_steps > learning_starts:
                loss = agent.learn(batch_size)
                if loss > 0:  # Si apprentissage effectif
                    current_loss = loss

            # Target network update
            if total_steps % target_update_freq == 0:
                agent.update_target()
                print(f"  → Target network updated at step {total_steps}")

            state = next_state
            total_reward += reward

        # =========================
        # Epsilon decay PAR ÉPISODE (à la fin)
        # =========================
        agent.decay_epsilon()

        # =========================
        # Logging amélioré
        # =========================
        if ep % 10 == 0:
            crash_marker = "💥" if crashed else "✅"
            print(
                f"Ep {ep:4d} {crash_marker} | "
                f"Reward: {total_reward:7.2f} | "
                f"Loss: {current_loss:6.4f} | "
                f"Epsilon: {agent.epsilon:.3f} | "
                f"Steps(ep): {episode_steps:3d} | "
                f"Buffer: {len(agent.buffer):5d}"
            )

    # =========================
    # Sauvegarde
    # =========================
    torch.save(agent.q_net.state_dict(), "v0_highway_dqn.pth")
    print("✅ Modèle sauvegardé : v0_highway_dqn.pth")


if __name__ == "__main__":
    main()