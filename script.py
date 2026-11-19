import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import csv
import os
import numpy as np

# 1. Configuração do Novo MediaPipe HandLandmarker
base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=2
)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Configuração dos arquivos CSV separados
CSV_NOTAS = 'gestos_notas.csv'  # Mão Direita (Notas fundamentais)
CSV_ACORDES = 'gestos_acordes.csv'  # Mão Esquerda (Modificadores de acorde)


def inicializar_csv(caminho_arquivo):
    if not os.path.exists(caminho_arquivo):
        with open(caminho_arquivo, mode='w', newline='') as f:
            writer = csv.writer(f)
            cabecalho = ['label']
            for i in range(21):
                cabecalho.extend([f'x{i}', f'y{i}', f'z{i}'])
            writer.writerow(cabecalho)


inicializar_csv(CSV_NOTAS)
inicializar_csv(CSV_ACORDES)


def extrair_coordenadas_normalizadas(hand_landmarks):
    """
    Extrai os 21 pontos (x, y, z) do novo objeto HandLandmarker e normaliza
    em relação ao pulso (ponto 0) e à escala máxima da mão.
    """
    # Converte os landmarks da nova API em uma matriz (21, 3)
    pontos = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
    pulso = pontos[0]
    pontos_relativos = pontos - pulso

    max_val = np.max(np.abs(pontos_relativos))
    if max_val > 0:
        pontos_normalizados = pontos_relativos / max_val
    else:
        pontos_normalizados = pontos_relativos

    return pontos_normalizados.flatten().tolist()


# Mapeamento de teclas para a Mão Esquerda (Acordes 1 a 4)
MAPA_ACORDES = {
    ord('a'): (1, "Maior"),
    ord('s'): (2, "Menor"),
    ord('d'): (3, "Maior 7a"),
    ord('f'): (4, "Menor 7a")
}

cap = cv2.VideoCapture(0)
cont_notas = {}
cont_acordes = {}

print("=== Coletor Dual com MediaPipe Moderno ===")
print("[MAO DIREITA - Notas] Segure de '0' a '9' para gravar a nota fundamental.")
print("[MAO ESQUERDA - Acordes] Segure 'a' (1: Maior), 's' (2: Menor), 'd' (3: Maj7), 'f' (4: m7).")
print("Pressione 'q' para sair.")

while cap.isOpened():
    sucesso, frame = cap.read()
    if not sucesso:
        continue

    # Espelha o frame para mapeamento natural de espelho
    h, w, _ = frame.shape

    # Prepara a imagem no formato exigido pela Tasks API
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    resultado = detector.detect(mp_image)

    tecla = cv2.waitKey(1) & 0xFF
    if tecla == ord('q'):
        break

    if resultado.hand_landmarks and resultado.handedness:
        # Itera sobre as mãos detectadas combinando landmarks e handedness
        for idx, hand_landmarks in enumerate(resultado.hand_landmarks):
            # Na API moderna, a categoria retorna 'Right' ou 'Left'
            lado_mao = resultado.handedness[idx][0].category_name

            # Desenha os pontos na tela manualmente
            for lm in hand_landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

            # Posição do pulso (ponto 0) para ancorar o texto visual
            pulso_x = int(hand_landmarks[0].x * w)
            pulso_y = int(hand_landmarks[0].y * h)

            # --- CENÁRIO 1: MÃO DIREITA (NOTAS FUNDAMENTAIS) ---
            if lado_mao == 'Right':
                cv2.putText(frame, "Mao Direita (Nota)", (pulso_x - 40, pulso_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)

                if ord('0') <= tecla <= ord('9'):
                    label_nota = tecla - ord('0')
                    features = extrair_coordenadas_normalizadas(hand_landmarks)

                    with open(CSV_NOTAS, mode='a', newline='') as f:
                        csv.writer(f).writerow([label_nota] + features)

                    cont_notas[label_nota] = cont_notas.get(label_nota, 0) + 1
                    cv2.putText(frame, f"Gravando NOTA {label_nota} (Total: {cont_notas[label_nota]})",
                                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # --- CENÁRIO 2: MÃO ESQUERDA (MODIFICADORES DE ACORDE) ---
            elif lado_mao == 'Left':
                cv2.putText(frame, "Mao Esquerda (Acorde)", (pulso_x - 40, pulso_y + 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

                if tecla in MAPA_ACORDES:
                    label_acorde, nome_acorde = MAPA_ACORDES[tecla]
                    features = extrair_coordenadas_normalizadas(hand_landmarks)

                    with open(CSV_ACORDES, mode='a', newline='') as f:
                        csv.writer(f).writerow([label_acorde] + features)

                    cont_acordes[label_acorde] = cont_acordes.get(label_acorde, 0) + 1
                    cv2.putText(frame,
                                f"Gravando ACORDE {label_acorde}: {nome_acorde} (Total: {cont_acordes[label_acorde]})",
                                (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)

    cv2.imshow('Captura Dual - MediaPipe Moderno', frame)

cap.release()
cv2.destroyAllWindows()
detector.close()