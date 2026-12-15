from math import pi, sin, cos, fabs
import numpy as np

class CartPole:
	def __init__(self):
		self.gravity = 9.8
		self.m_pole = 0.1
		self.m_total = 1.1
		self.length = 0.5
		# self.length is actually half the pole's length
		self.m_pole_times_length = self.m_pole * self.length
		self.force_mag = 10.
		self.tau = 0.02
		self.theta_threshold = 12 * 2 * pi / 360
		self.x_threshold = 2.4
		self.state = None
		self.steps_beyond_terminated = None
		self.reset()

	def step(self, action):
		x, x_dot, theta, theta_dot = self.state
		force = self.force_mag if action == 1 else -self.force_mag
		cos_theta, sin_theta = cos(theta), sin(theta)
		temp = (
			force + self.m_pole_times_length*theta_dot*theta_dot*sin_theta
		) / self.m_total
		theta_acc = (self.gravity*sin_theta - cos_theta*temp) / (
			self.length * (4/3 - self.m_pole*cos_theta*cos_theta/self.m_total)
		)
		x_acc = temp - self.m_pole_times_length*theta_acc*cos_theta/self.m_total
		x = x + self.tau*x_dot
		x_dot = x_dot + self.tau*x_acc
		theta = theta + self.tau*theta_dot
		theta_dot = theta_dot + self.tau*theta_acc
		self.state = (x, x_dot, theta, theta_dot)
		terminated = fabs(x) > self.x_threshold or fabs(theta) > self.theta_threshold
		if not terminated:
			reward = 1.
		elif self.steps_beyond_terminated is None:
			self.steps_beyond_terminated = 0
			reward = 1.
		else:
			self.steps_beyond_terminated += 1
			reward = 0.
		return np.array(self.state, dtype=np.float32), reward, terminated

	def reset(self):
		self.state = np.random.uniform(low= -0.05, high= 0.05, size= 4)
		self.steps_beyond_terminated = None
		return np.array(self.state, dtype=np.float32), 0., False

import torch
import torch.nn as nn
import torch.optim as optim
from random import seed, sample
from matplotlib import pyplot as plt

device = torch.device('cpu')

class QNetwork(nn.Module):
	def __init__(self, state_size, action_size):
		super().__init__()
		torch.manual_seed(251214)
		self.__fc1 = nn.Linear(state_size, 64)
		self.__fc2 = nn.Linear(64, 64)
		self.__fc3 = nn.Linear(64, action_size)
		self.to(device)
	
	def forward(self, x):
		x = nn.functional.relu(self.__fc1(x))
		x = nn.functional.relu(self.__fc2(x))
		x = self.__fc3(x)
		return x

class DQNAgent:
	def __init__(self, state_size, action_size, lr= .0025):
		seed(221215)
		self.action_size = action_size
		self.q_network_local = QNetwork(state_size, action_size).to(device)
		self.q_network_targ = QNetwork(state_size, action_size).to(device)
		self.optim = optim.Adam(self.q_network_local.parameters(), lr)
	
	def act(self, state, eps= 0.):
		state_tensor = torch.from_numpy(state).float().unsqueeze(0).to(device)
		self.q_network_local.eval()
		with torch.no_grad():
			action_values = self.q_network_local(state_tensor)
		self.q_network_local.train()
		if np.random.random() > eps:
			return action_values.argmax().item()
		else:
			return np.random.randint(self.action_size)
	
	def learn(self, experiences, gamma= .99):
		states, actions, rewards, next_states, dones = zip(*experiences)
		states = torch.from_numpy(np.vstack(states)).float().to(device)
		actions = torch.from_numpy(np.vstack(actions)).long().to(device)
		rewards = torch.from_numpy(np.vstack(rewards)).float().to(device)
		next_states = torch.from_numpy(np.vstack(next_states)).float().to(device)
		dones = torch.from_numpy(np.vstack(dones).astype(np.uint8)).float().to(device)
		q_targets_next = self.q_network_targ(next_states).detach().max(1)[0].unsqueeze(1)
		q_targets = rewards + gamma * q_targets_next * (1 - dones)
		q_expected = self.q_network_local(states).gather(1, actions)
		loss = nn.MSELoss()(q_expected, q_targets)
		self.optim.zero_grad()
		loss.backward()
		self.optim.step()
		self.soft_update(self.q_network_local, self.q_network_targ, tau= .001)
	
	def soft_update(self, local_model, target_model, tau):
		for target_param, local_param in zip(target_model.parameters(), local_model.parameters()):
			target_param.data.copy_(tau * local_param.data + (1. - tau) * target_param.data)

SHOW_LEARNING_CURVE = True
TESTING = True

agent = DQNAgent(4, 2)

# training
from collections import deque

buffer = deque(maxlen= 10000)
learning_log = []
plt.figure()
for episode in range(1, 601):
	cart_pole = CartPole()
	state = cart_pole.reset()[0]
	eps = max(.99**episode, .2)
	cumulative_reward = 0.
	for step in range(500):
		action = agent.act(state, eps)
		next_state, reward, done = cart_pole.step(action)
		cumulative_reward += reward
		buffer.append((state, action, reward, next_state, done))
		if len(buffer) >= 128:
			agent.learn(sample(buffer, 128))
		state = next_state
		if done:
			break
	if episode % 10 == 0:
		print('Episode %d: Finished training. Reward: %.3f'%(episode, cumulative_reward))
	learning_log.append(cumulative_reward)
if SHOW_LEARNING_CURVE:
	plt.title('Steps before termination')
	plt.plot(learning_log, color= 'red')
	plt.show()

# testing
if TESTING:
	avg_reward = 0.
	for episode in range(100):
		cart_pole = CartPole()
		state = cart_pole.reset()[0]
		cumulative_reward = 0.
		done = False
		while not done:
			action = agent.act(state)
			next_state, reward, done = cart_pole.step(action)
			cumulative_reward += reward
			state = next_state
		avg_reward += cumulative_reward
	avg_reward /= 100
	print("Average reward over 100 test episodes: %.3f"%avg_reward)

# visualisation
import tkinter as tk
from threading import Thread
from sys import exit
from time import sleep

class Game:
	def __init__(self, root):
		self.cart_pole = CartPole()
		self.root = root
		self.width = 600
		self.height = 400
		self.root.geometry('600x400')
		self.canvas = tk.Canvas(root, width= self.width, height= self.height)
		self.canvas.pack()
		self.draw()

	def draw(self):
		self.canvas.delete('all')
		world_width = self.cart_pole.x_threshold * 2
		scale = self.width / world_width
		pole_width = 10.
		pole_length = scale * (2 * self.cart_pole.length)
		cart_width, cart_height = 50., 30.
		x = self.cart_pole.state
		offset = cart_height / 4
		cartx, carty = x[0]*scale + self.width/2, 300
		l, r, t, b = -cart_width / 2, cart_width / 2, cart_height / 2, -cart_height / 2
		coords = [
			l + cartx, b + carty,
			l + cartx, t + carty,
			r + cartx, t + carty,
			r + cartx, b + carty
		]
		self.canvas.create_polygon(coords, outline= 'black', fill= 'black')
		l, r, t, b = -pole_width / 2, pole_width / 2, pole_length - pole_width / 2, -pole_width / 2
		cos_theta, sin_theta = cos(-x[2]), sin(-x[2])
		coords = [
			l*cos_theta - b*sin_theta + cartx, -l*sin_theta - b*cos_theta + carty - offset,
			l*cos_theta - t*sin_theta + cartx, -l*sin_theta - t*cos_theta + carty - offset,
			r*cos_theta - t*sin_theta + cartx, -r*sin_theta - t*cos_theta + carty - offset,
			r*cos_theta - b*sin_theta + cartx, -r*sin_theta - b*cos_theta + carty - offset
		]
		self.canvas.create_polygon(coords, outline= '#ca9865', fill= '#ca9865')
		self.canvas.create_line(0, carty, self.width, carty)
		self.root.after(50, self.draw)

root = tk.Tk()
root.protocol("WM_DELETE_WINDOW", exit)
root.title('Cart-Pole')
game = Game(root)

def agent_demo():
	while True:
		state = game.cart_pole.reset()[0]
		done = False
		while not done:
			action = agent.act(state)
			state, _, done = game.cart_pole.step(action)
			sleep(.1)

Thread(target= agent_demo, daemon= True).start()
root.mainloop()