
import matplotlib.pyplot as plt


def plot_reward_terms(timesteps, reaching_vals, action_rate_vals, joint_vel_vals):
    """
    Plots reaching object reward, penalties, and overall reward over time.

    Parameters:
    - timesteps: list or array of simulation steps
    - reaching_vals: list of floats, reaching_object term values
    - action_rate_vals: list of floats, action_rate penalty values
    - joint_vel_vals: list of floats, joint_vel penalty values
    """
    overall_vals = [r + a + j for r, a, j in zip(reaching_vals, action_rate_vals, joint_vel_vals)]

    plt.figure()
    plt.plot(timesteps, reaching_vals)
    plt.title("Reaching Object Distance Reward")
    plt.xlabel("Simulation Step")
    plt.ylabel("Reward (distance term × weight)")
    plt.grid(True)

    plt.figure()
    plt.plot(timesteps, action_rate_vals)
    plt.title("Action Rate Penalty")
    plt.xlabel("Simulation Step")
    plt.ylabel("Penalty (action rate × weight)")
    plt.grid(True)

    plt.figure()
    plt.plot(timesteps, joint_vel_vals)
    plt.title("Joint Velocity Penalty")
    plt.xlabel("Simulation Step")
    plt.ylabel("Penalty (joint velocity × weight)")
    plt.grid(True)

    plt.figure()
    plt.plot(timesteps, overall_vals)
    plt.title("Overall Reward")
    plt.xlabel("Simulation Step")
    plt.ylabel("Sum of rewards and penalties")
    plt.grid(True)

    plt.show()