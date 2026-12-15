"""On-policy PPO with one likelihood ratio per executed waypoint sequence."""

import torch
from torch.nn.utils import clip_grad_norm_


def likelihood(dist, actions, used):
    # Both policies see the same latent action. The deterministic waypoint
    # transform is outside the density, including saturation at joint limits.
    mask = torch.arange(actions.shape[1], device=actions.device)[None, :] < used[:, None]
    logp = (dist.log_prob(actions).sum(-1) * mask).sum(-1)
    entropy = (dist.entropy().mean(-1) * mask).sum(-1) / used
    return logp, entropy


def advantages(rewards, discounts, values, bootstrap, lam=0.95):
    # discount is gamma**executed_steps, zero at finite-horizon terminals.
    next_value = bootstrap
    carry = torch.zeros_like(bootstrap)
    result = torch.empty_like(rewards)
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + discounts[i] * next_value - values[i]
        carry = delta + lam * discounts[i] * carry
        result[i] = carry
        next_value = values[i]
    return result


@torch.no_grad()
def collect(env, net, steps):
    rows = []
    for _ in range(steps):
        obs = env.observe()
        dist, value = net(*obs)
        actions = dist.sample()
        reward, discount, used, info = env.step(actions)
        logp, _ = likelihood(dist, actions, used)
        rows.append(
            (
                *obs,
                actions,
                used,
                logp,
                value,
                reward,
                discount,
                info["success"],
                info["collision"],
                info["done"],
                info["errors"],
                info["components"],
            )
        )
    *inputs, values, rewards, discounts, success, hits, done, errors, components = map(
        torch.stack, zip(*rows)
    )
    _, bootstrap = net(*env.observe())
    adv = advantages(rewards, discounts, values, bootstrap)
    returns = adv + values
    norm = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-6)
    stats = {
        "reward": rewards.mean().item(),
        "episodes": done.sum().item(),
        "successes": success.sum().item(),
        "collisions": hits.sum().item(),
        "base_m": errors[:, :, 0].mean().item(),
        "eef_m": errors[:, :, 2].mean().item(),
    }
    stats.update(
        yaw_rad=errors[:, :, 1].mean().item(),
        eef_rad=errors[:, :, 3].mean().item(),
        control_steps=inputs[-2].sum().item(),
    )
    stats.update(
        dict(
            zip(
                ("reward_task", "reward_clearance", "reward_action", "reward_terminal"),
                components.mean((0, 1)).tolist(),
                strict=True,
            )
        )
    )
    if stats["episodes"]:
        stats["success_rate"] = stats["successes"] / stats["episodes"]
        stats["collision_rate"] = stats["collisions"] / stats["episodes"]
    return [v.flatten(0, 1) for v in (*inputs, norm, returns)], stats


def update(net, optimizer, batch, epochs, batch_size):
    size = len(batch[0])
    stats = []
    for _ in range(epochs):
        for idx in torch.randperm(size, device=batch[0].device).split(batch_size):
            state, goal, image, actions, used, old_logp, adv, returns = (a[idx] for a in batch)
            dist, value = net(state, goal, image)
            logp, entropy = likelihood(dist, actions, used)
            delta = logp - old_logp
            ratio = delta.clamp(-20, 20).exp()
            approx_kl = ((ratio - 1) - delta).mean().detach()
            if stats and approx_kl.item() > 0.05:
                break
            actor = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            critic = 0.5 * (value - returns).square().mean()
            loss = actor + 0.5 * critic - 0.001 * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = clip_grad_norm_(net.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            stats.append(
                torch.stack(
                    (
                        actor.detach(),
                        critic.detach(),
                        approx_kl,
                        entropy.mean().detach(),
                        grad,
                        (ratio.detach().sub(1).abs() > 0.2).float().mean(),
                    )
                )
            )
        else:
            continue
        break
    keys = ("policy_loss", "value_loss", "kl", "entropy", "grad_norm", "clip_fraction")
    return dict(zip(keys, torch.stack(stats).mean(0).tolist(), strict=True))
