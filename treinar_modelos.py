import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


# 1. Dataset Customizado para ler os CSVs do MediaPipe
class GestosDataset(Dataset):
    def __init__(self, caminho_csv):
        df = pd.read_csv(caminho_csv)
        # A primeira coluna é o 'label' (classe)
        self.y = torch.tensor(df.iloc[:, 0].values, dtype=torch.long)
        # As colunas seguintes (1 em diante) são as 63 coordenadas (x, y, z de 21 pontos)
        self.X = torch.tensor(df.iloc[:, 1:].values, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 2. Arquitetura da Rede Neural Profunda (DNN)
class GestosDNN(nn.Module):
    def __init__(self, input_dim=63, num_classes=7):
        super(GestosDNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)

        # Camada de saída: 'num_classes' define o número de neurônios finais
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout(x)

        x = self.fc3(x)
        return x


def treinar_modelo(caminho_csv, nome_modelo, num_classes, epochs=50):
    print(f"\n--- Iniciando Treinamento para: {nome_modelo} ({num_classes} classes) ---")

    if not pd.io.common.file_exists(caminho_csv):
        print(f"[Aviso] Arquivo {caminho_csv} não encontrado. Pule este se não foi coletado.")
        return

    dataset = GestosDataset(caminho_csv)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    model = GestosDNN(input_dim=63, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Loop de Treinamento
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        epoch_loss = running_loss / len(dataset)
        epoch_acc = correct / total

        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Época [{epoch + 1}/{epochs}] | Loss: {epoch_loss:.4f} | Acurácia: {epoch_acc * 100:.2f}%")

    # Salva os pesos do modelo treinado
    torch.save(model.state_dict(), f"modelo_{nome_modelo}.pth")
    print(f"Modelo salvo com sucesso como: modelo_{nome_modelo}.pth")


if __name__ == "__main__":
    # Treina o modelo de Notas (7 classes: 0 a 6 para Dó, Ré, Mi, Fá, Sol, Lá, Si)
    treinar_modelo('gestos_notas.csv', 'notas', num_classes=7, epochs=50)

    # Treina o modelo de Acordes (4 classes: 1 a 4 para Maior, Menor, Maj7, m7)
    treinar_modelo('gestos_acordes.csv', 'acordes', num_classes=4, epochs=50)