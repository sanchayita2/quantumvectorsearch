import numpy as np
from qiskit.circuit import QuantumRegister, ClassicalRegister, QuantumCircuit
from qiskit_aer import StatevectorSimulator
import pickle
import json
import ollama
import sys

sys.stdout.reconfigure(encoding='utf-8')

centroids = np.load("C:/Users/mitra/OneDrive/Desktop/CSMiner/quantum/.save/centroids.npy")

query_text = "search_query: " + sys.argv[1]
vector=ollama.embed(
  model='hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:Q4_K_S',
  input=query_text,
).embeddings

vector = np.array(vector)[:,:512][0]
query = vector / np.linalg.norm(vector, keepdims=True)

qreg = QuantumRegister(9, name='query')
treg = QuantumRegister(9, name='target')
anc = QuantumRegister(1, name='ancilla')
creg = ClassicalRegister(1, name='measure')

swap = QuantumCircuit(anc, qreg, treg, creg)
swap.h(anc)
for i in range(9):
    swap.cswap(anc, qreg[i], treg[i])
swap.h(anc)

backend = StatevectorSimulator()
probabilities = []

for i in range(len(centroids)):
    circ = QuantumCircuit(anc, qreg, treg, creg)

    circ.initialize(query, qreg)
    circ.initialize(centroids[i], treg, normalize=True)
    circ = circ.compose(swap)
    
    result = backend.run(circ).result()
    statevector = result.get_statevector()
    
    n = len(qreg) + len(treg)
    anc0_indices = [i for i in range(2**(n+1)) if i % 2 == 0]

    prob0 = sum(abs(statevector.data[i])**2 for i in anc0_indices)
    probabilities.append(prob0)

squared_dot_products = [2 * p - 1 for p in probabilities]

max_id = np.argmax(squared_dot_products)

with open('C:/Users/mitra/OneDrive/Desktop/CSMiner/quantum/.save/ivf.pkl', 'rb') as file:
    ivf = pickle.load(file)

embeddings = np.load("C:/Users/mitra/OneDrive/Desktop/CSMiner/quantum/.save/embeddings.npy")[ivf[max_id]]

probabilities = []

for i in range(len(embeddings)):
    circ = QuantumCircuit(anc, qreg, treg, creg)

    circ.initialize(query, qreg)
    circ.initialize(embeddings[i], treg)
    circ = circ.compose(swap)
    
    result = backend.run(circ).result()
    statevector = result.get_statevector()
    
    n = len(qreg) + len(treg)
    anc0_indices = [i for i in range(2**(n+1)) if i % 2 == 0]

    prob0 = sum(abs(statevector.data[i])**2 for i in anc0_indices)
    probabilities.append(prob0)

squared_dot_products = [2 * p - 1 for p in probabilities]

top_ids = np.argpartition(squared_dot_products, -3)[-3:]

with open("C:/Users/mitra/OneDrive/Desktop/CSMiner/quantum/.save/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

for i in top_ids:
    print(chunks[ivf[max_id][i]])