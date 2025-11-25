import pygame
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import math

pygame.init()

# ----------------------------------------
# GAME CONSTANTS
# ----------------------------------------
WIDTH, HEIGHT = 900, 500
WIN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Advanced Atari Pong – Deep RL AI")

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (100, 100, 100)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLUE = (100, 150, 255)
FPS = 60

PADDLE_W, PADDLE_H = 15, 100
BALL_R = 10

PLAYER_SPEED = 7
MAX_BALL_SPEED = 15


# ----------------------------------------
# DQN MODEL
# ----------------------------------------
class DQN(nn.Module):

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(nn.Linear(5, 64), nn.ReLU(),
                                   nn.Linear(64, 64), nn.ReLU(),
                                   nn.Linear(64, 3))

    def forward(self, x):
        return self.model(x)


# ----------------------------------------
# REPLAY BUFFER
# ----------------------------------------
class ReplayBuffer:

    def __init__(self, size=50000):
        self.buffer = deque(maxlen=size)

    def add(self, exp):
        self.buffer.append(exp)

    def sample(self, batch=256):
        sample = random.sample(self.buffer, min(len(self.buffer), batch))
        s, a, r, s2, done = zip(*sample)
        return (torch.FloatTensor(s), torch.LongTensor(a),
                torch.FloatTensor(r), torch.FloatTensor(s2),
                torch.FloatTensor(done))


# ----------------------------------------
# GAME OBJECTS
# ----------------------------------------
class Paddle:

    def __init__(self, x):
        self.x = x
        self.y = HEIGHT // 2 - PADDLE_H // 2
        self.speed = PLAYER_SPEED

    def move(self, dy):
        self.y += dy
        self.y = max(0, min(HEIGHT - PADDLE_H, self.y))

    def draw(self, win):
        pygame.draw.rect(win, WHITE, (self.x, self.y, PADDLE_W, PADDLE_H))


class Ball:

    def __init__(self):
        self.reset()

    def reset(self):
        self.x = float(WIDTH // 2)
        self.y = float(HEIGHT // 2)
        angle = random.uniform(-0.5, 0.5)
        speed = 7.0
        self.vel_x = speed * (1 if random.random() > .5 else -1)
        self.vel_y = speed * math.sin(angle)

    def move(self):
        self.x += self.vel_x
        self.y += self.vel_y
        if self.y < 0 or self.y > HEIGHT:
            self.vel_y *= -1

    def clamp_speed(self):
        speed = math.sqrt(self.vel_x**2 + self.vel_y**2)
        if speed > MAX_BALL_SPEED:
            self.vel_x = (self.vel_x / speed) * MAX_BALL_SPEED
            self.vel_y = (self.vel_y / speed) * MAX_BALL_SPEED

    def draw(self, win):
        pygame.draw.circle(win, WHITE, (int(self.x), int(self.y)), BALL_R)


# ----------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------
def get_state(ball, ai):
    return np.array([
        ball.x / WIDTH, ball.y / HEIGHT, ball.vel_x / 10, ball.vel_y / 10,
        ai.y / HEIGHT
    ],
                    dtype=np.float32)


def draw_field():
    WIN.fill(BLACK)
    for i in range(0, HEIGHT, 20):
        pygame.draw.rect(WIN, GRAY, (WIDTH // 2 - 2, i, 4, 10))


# ----------------------------------------
# GAME LOOP WITH DQN AI
# ----------------------------------------
def game():
    clock = pygame.time.Clock()
    player = Paddle(30)
    ai = Paddle(WIDTH - 30 - PADDLE_W)
    ball = Ball()

    dqn = DQN()
    target = DQN()
    target.load_state_dict(dqn.state_dict())
    optimiz = optim.Adam(dqn.parameters(), lr=0.001)

    memory = ReplayBuffer()

    epsilon = 1.0
    score_p, score_ai = 0, 0
    frame = 0
    paused = False
    last_loss = 0.0

    font = pygame.font.SysFont("Consolas", 32)
    small_font = pygame.font.SysFont("Consolas", 18)

    running = True
    while running:
        clock.tick(FPS)

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                if e.key == pygame.K_r:
                    score_p, score_ai = 0, 0
                    ball.reset()
                    epsilon = 1.0
                    memory.buffer.clear()

        if paused:
            pause_text = font.render("PAUSED - Press SPACE to continue", True,
                                     BLUE)
            WIN.blit(pause_text, (WIDTH // 2 - 250, HEIGHT // 2))
            pygame.display.update()
            continue

        frame += 1

        keys = pygame.key.get_pressed()
        if keys[pygame.K_w]: player.move(-PLAYER_SPEED)
        if keys[pygame.K_s]: player.move(PLAYER_SPEED)

        state = get_state(ball, ai)

        if random.random() < epsilon:
            action = random.randint(0, 2)
        else:
            with torch.no_grad():
                q = dqn(torch.FloatTensor(state))
                action = torch.argmax(q).item()

        if action == 0:
            ai.move(-5)
        elif action == 2:
            ai.move(5)

        old_x = ball.x
        ball.move()

        reward = 0.0
        done = 0.0

        if (player.x < ball.x < player.x + PADDLE_W
                and player.y < ball.y < player.y + PADDLE_H):
            ball.vel_x *= -1.1
            ball.vel_y += random.uniform(-1, 1)
            ball.clamp_speed()

        if (ai.x < ball.x < ai.x + PADDLE_W
                and ai.y < ball.y < ai.y + PADDLE_H):
            ball.vel_x *= -1.1
            ball.vel_y += random.uniform(-1, 1)
            ball.clamp_speed()
            reward = 20.0
        else:
            reward = -abs(ai.y + PADDLE_H / 2 - ball.y) / 120

        if ball.x < 0:
            score_ai += 1
            reward = 30.0
            done = 1.0
            ball.reset()

        if ball.x > WIDTH:
            score_p += 1
            reward = -30.0
            done = 1.0
            ball.reset()

        new_state = get_state(ball, ai)

        memory.add((state, action, reward, new_state, done))

        if len(memory.buffer) > 2000:
            s, a, r, s2, d = memory.sample()

            q = dqn(s)
            q = q.gather(1, a.unsqueeze(1)).squeeze()

            with torch.no_grad():
                target_q = target(s2).max(1)[0]
                y = r + 0.99 * target_q * (1 - d)

            loss = (q - y).pow(2).mean()
            last_loss = loss.item()
            optimiz.zero_grad()
            loss.backward()
            optimiz.step()

        if frame % 300 == 0:
            target.load_state_dict(dqn.state_dict())

        if epsilon > 0.05:
            epsilon *= 0.9994

        draw_field()
        ball.draw(WIN)
        player.draw(WIN)
        ai.draw(WIN)

        score_text = font.render(f"{score_p} : {score_ai}", True, WHITE)
        WIN.blit(score_text, (WIDTH // 2 - 50, 20))

        eps_text = small_font.render(f"Epsilon: {epsilon:.3f}", True, GREEN)
        WIN.blit(eps_text, (10, 10))

        loss_text = small_font.render(f"Loss: {last_loss:.2f}", True, GREEN)
        WIN.blit(loss_text, (10, 35))

        mem_text = small_font.render(f"Memory: {len(memory.buffer)}", True,
                                     GREEN)
        WIN.blit(mem_text, (10, 60))

        fps_text = small_font.render(f"FPS: {int(clock.get_fps())}", True,
                                     BLUE)
        WIN.blit(fps_text, (WIDTH - 100, 10))

        controls_text = small_font.render(
            "W/S: Move | SPACE: Pause | R: Reset", True, GRAY)
        WIN.blit(controls_text, (WIDTH // 2 - 180, HEIGHT - 25))

        pygame.display.update()

    pygame.quit()


if __name__ == "__main__":
    game()
