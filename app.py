from flask import Flask, render_template, request, jsonify
import torch
import numpy as np
from dqn import DQN

app = Flask(__name__)

# Load model
num_states = 4
num_actions = 2

model = DQN(num_states, num_actions)
model.load_state_dict(torch.load("runs/flappybirdv0.pt", map_location="cpu"))
model.eval()

@app.route('/')
def home():
    return render_template('index.html')

# AI decision API
@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    state = np.array(data["state"], dtype=np.float32)

    state = torch.tensor(state).unsqueeze(0)

    with torch.no_grad():
        action = model(state).argmax().item()

    return jsonify({"action": action})

if __name__ == "__main__":
    app.run(debug=True)