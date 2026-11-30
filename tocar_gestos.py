from collections import Counter, deque
import os
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import mido
import numpy as np
import torch
import torch.nn as nn

# Tenta importar pyfluidsynth para reprodução direta de áudio
try:
    import fluidsynth
    HAS_FLUIDSYNTH = True
except ImportError:
    HAS_FLUIDSYNTH = False

#       PARA EXECUTAR SEM GPU:
# CUDA_VISIBLE_DEVICES="" python tocar_gestos.py
# ==========================================
# 1. Arquitetura da DNN
# ==========================================
class GestosDNN(nn.Module):
    def __init__(self, input_dim=66, num_classes=7):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)

        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.dropout(self.relu(self.bn1(self.fc1(x))))
        x = self.dropout(self.relu(self.bn2(self.fc2(x))))
        return self.fc3(x)


def carregar_modelo_adaptativo(caminho_pth, num_classes, device):
    state_dict = torch.load(caminho_pth, map_location=device)
    # Detecta automaticamente se o .pth foi salvo com 63 ou 66 entradas
    input_dim = state_dict["fc1.weight"].shape[1]
    modelo = GestosDNN(input_dim=input_dim, num_classes=num_classes).to(device)
    modelo.load_state_dict(state_dict)
    modelo.eval()
    return modelo, input_dim


# ==========================================
# 2. Mapeamento Musical (Dó a Si + Acordes)
# ==========================================
NOTAS_MIDI = {
    0: (60, "Do"),
    1: (62, "Re"),
    2: (64, "Mi"),
    3: (65, "Fa"),
    4: (67, "Sol"),
    5: (69, "La"),
    6: (71, "Si"),
}

INTERVALOS_ACORDES = {
    0: ([0, 4, 7], "Maior"),
    1: ([0, 3, 7], "Menor"),
    2: ([0, 4, 7, 11], "Maj7"),
    3: ([0, 3, 7, 10], "m7"),
}


def calcular_notas_midi(idx_nota, idx_acorde=None):
    nota_base, nome_nota = NOTAS_MIDI.get(idx_nota, (60, "Do"))
    if idx_acorde is None:
        return [nota_base], f"{nome_nota} (nota)"

    intervalos, sufixo = INTERVALOS_ACORDES.get(idx_acorde, ([0, 4, 7], "Maior"))
    notas = [min(127, max(0, nota_base + semitons)) for semitons in intervalos]
    return notas, f"{nome_nota} {sufixo}"


# ==========================================
# 3. Extração de Features (63 coords + 3 distâncias do polegar)
# ==========================================
def extrair_features(hand_landmarks, incluir_extras=True):
    pontos = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    pulso = pontos[0]
    relativos = pontos - pulso
    max_val = np.max(np.abs(relativos))
    norm = relativos / max_val if max_val > 0 else relativos

    base_63 = norm.flatten()
    if not incluir_extras:
        return base_63

    # Distâncias normalizadas que ajudam a separar polegar aberto (5) vs recolhido (4)
    dist_polegar_medio = np.linalg.norm(norm[4] - norm[9])
    dist_polegar_mindinho = np.linalg.norm(norm[4] - norm[20])
    dist_polegar_base = np.linalg.norm(norm[4] - norm[2])

    extras = np.array([dist_polegar_medio, dist_polegar_mindinho, dist_polegar_base], dtype=np.float32)
    return np.concatenate([base_63, extras])


# ==========================================
# 4. Estabilizador Temporal por Janela Deslizante
# ==========================================
class EstabilizadorGestos:
    def __init__(self, janela=6, min_votos=4, min_confianca=0.65):
        self.historico = deque(maxlen=janela)
        self.min_votos = min_votos
        self.min_confianca = min_confianca
        self.estado_confirmado = None

    def reset(self):
        self.historico.clear()
        self.estado_confirmado = None

    def atualizar(self, classe_predita, confianca):
        if classe_predita is not None and confianca >= self.min_confianca:
            self.historico.append(classe_predita)
        elif classe_predita is None:
            self.historico.append(None)

        if not self.historico:
            return self.estado_confirmado

        contagem = Counter(self.historico)
        candidato, votos = contagem.most_common(1)[0]

        if votos >= self.min_votos:
            self.estado_confirmado = candidato

        return self.estado_confirmado


# ==========================================
# 5. Áudio: MIDI + FluidSynth (para você ouvir o som)
# ==========================================
class SintetizadorSaida:
    def __init__(self, soundfont_path="FluidR3_GM.sf2", nome_porta="GestosMusicais"):
        self.porta_midi = None
        self.nome_porta = None
        self.fs = None
        self.notas_ativas = []

        # Configura porta MIDI (se disponível)
        try:
            portas = mido.get_output_names()
            try:
                self.porta_midi = mido.open_output(nome_porta, virtual=True)
                self.nome_porta = f"Virtual:{nome_porta}"
            except (NotImplementedError, OSError, RuntimeError):
                if portas:
                    self.porta_midi = mido.open_output(portas[0])
                    self.nome_porta = portas[0]
        except Exception as e:
            print(f"[Aviso MIDI] Não foi possível abrir porta MIDI: {e}")

        # Configura FluidSynth para reprodução de áudio local
        if HAS_FLUIDSYNTH and os.path.exists(soundfont_path):
            self.fs = fluidsynth.Synth()
            self.fs.start()
            sfid = self.fs.sfload(soundfont_path)
            self.fs.program_select(0, sfid, 0, 0)  # Canal 0, Piano acústico GM
            print(f"[Áudio] FluidSynth ativo com SoundFont: {soundfont_path}")
        else:
            print(
                "[Aviso Áudio] Para ouvir o som direto pelo Python, instale 'pyfluidsynth' "
                "e coloque um arquivo .sf2 (ex.: FluidR3_GM.sf2) na pasta do projeto."
            )

    def atualizar_notas(self, notas_atuais, canal=0, velocidade=96):
        if notas_atuais == self.notas_ativas:
            return

        for n in self.notas_ativas:
            if n not in notas_atuais:
                if self.porta_midi:
                    self.porta_midi.send(mido.Message("note_off", note=n, velocity=0, channel=canal))
                if self.fs:
                    self.fs.noteoff(canal, n)

        for n in notas_atuais:
            if n not in self.notas_ativas:
                if self.porta_midi:
                    self.porta_midi.send(mido.Message("note_on", note=n, velocity=velocidade, channel=canal))
                if self.fs:
                    self.fs.noteon(canal, n, velocidade)

        self.notas_ativas = list(notas_atuais)

    def fechar(self):
        self.atualizar_notas([])
        if self.porta_midi:
            self.porta_midi.close()
        if self.fs:
            self.fs.delete()


# ==========================================
# 6. Loop Principal
# ==========================================
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    modelo_notas, dim_notas = carregar_modelo_adaptativo("modelo_notas.pth", num_classes=7, device=device)
    modelo_acordes, dim_acordes = carregar_modelo_adaptativo("modelo_acordes.pth", num_classes=4, device=device)

    base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.75,
        min_hand_presence_confidence=0.75,
        min_tracking_confidence=0.7,
    )
    detector = vision.HandLandmarker.create_from_options(options)

    saida_som = SintetizadorSaida(soundfont_path="FluidR3_GM.sf2")
    est_nota = EstabilizadorGestos(janela=6, min_votos=4, min_confianca=0.65)
    est_acorde = EstabilizadorGestos(janela=6, min_votos=4, min_confianca=0.65)
    est_mao_esq_presente = EstabilizadorGestos(janela=5, min_votos=3, min_confianca=0.7)

    cap = cv2.VideoCapture(0)
    print("=== Sintetizador por Gestos (Estabilizado + Áudio) ===")
    print("Pressione 'q' para sair.")

    try:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            resultado = detector.detect(mp_image)

            mao_direita_lm = None
            mao_esquerda_lm = None

            if resultado.hand_landmarks and resultado.handedness:
                # Ordena detecções por maior confiança de handedness
                candidatos = []
                for idx, hand_landmarks in enumerate(resultado.hand_landmarks):
                    cat = resultado.handedness[idx][0]
                    lado = cat.category_name
                    score = float(cat.score)
                    centro_x = float(np.mean([lm.x for lm in hand_landmarks]))
                    candidatos.append((score, lado, centro_x, hand_landmarks))

                candidatos.sort(key=lambda item: item[0], reverse=True)

                for score, lado, centro_x, hand_landmarks in candidatos:
                    if score < 0.65:
                        continue

                    # Regra de desempate/consistência na imagem espelhada:
                    # se houver apenas uma mão e o score for limítrofe, usa a posição x
                    lado_efetivo = lado
                    if len(candidatos) == 1 and score < 0.80:
                        lado_efetivo = "Right" if centro_x >= 0.5 else "Left"

                    if lado_efetivo == "Right" and mao_direita_lm is None:
                        mao_direita_lm = hand_landmarks
                    elif lado_efetivo == "Left" and mao_esquerda_lm is None:
                        mao_esquerda_lm = hand_landmarks

                    for lm in hand_landmarks:
                        cx, cy = int(lm.x * w), int(lm.y * h)
                        cv2.circle(frame, (cx, cy), 4, (0, 255, 255), -1)

                    px, py = int(hand_landmarks[0].x * w), int(hand_landmarks[0].y * h)
                    cv2.putText(
                        frame, f"{lado_efetivo} ({score:.2f})", (px - 25, py - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2,
                    )

            with torch.no_grad():
                if mao_direita_lm is not None:
                    feat_nota = extrair_features(mao_direita_lm, incluir_extras=(dim_notas == 66))
                    tensor_nota = torch.from_numpy(feat_nota).unsqueeze(0).to(device)
                    probs_nota = torch.softmax(modelo_notas(tensor_nota), dim=1)[0]
                    conf_nota, pred_nota = torch.max(probs_nota, dim=0)
                    nota_estavel = est_nota.atualizar(int(pred_nota.item()), float(conf_nota.item()))

                    if mao_esquerda_lm is not None:
                        mao_esq_estavel = est_mao_esq_presente.atualizar(1, 1.0)
                        feat_acorde = extrair_features(mao_esquerda_lm, incluir_extras=(dim_acordes == 66))
                        tensor_acorde = torch.from_numpy(feat_acorde).unsqueeze(0).to(device)
                        probs_acorde = torch.softmax(modelo_acordes(tensor_acorde), dim=1)[0]
                        conf_acorde, pred_acorde = torch.max(probs_acorde, dim=0)
                        acorde_pred = int(pred_acorde.item())
                        acorde_conf = float(conf_acorde.item())
                    else:
                        mao_esq_estavel = est_mao_esq_presente.atualizar(0, 1.0)
                        acorde_pred = None
                        acorde_conf = 0.0

                    acorde_estavel = (
                        est_acorde.atualizar(acorde_pred, acorde_conf)
                        if mao_esq_estavel == 1
                        else None
                    )

                    if nota_estavel is not None:
                        notas_alvo, descricao = calcular_notas_midi(nota_estavel, acorde_estavel)
                        saida_som.atualizar_notas(notas_alvo)
                    else:
                        descricao = "Estabilizando nota..."
                else:
                    est_nota.reset()
                    est_acorde.reset()
                    est_mao_esq_presente.reset()
                    saida_som.atualizar_notas([])
                    descricao = "Silencio (mao direita ausente)"

            cv2.putText(
                frame, f"Som: {descricao}", (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
            )
            cv2.imshow("Inferencia Musical - Gestos", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        saida_som.fechar()
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()