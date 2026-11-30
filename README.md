# Sintetizador Musical por Gestos das Mãos (DNN + MediaPipe + FluidSynth)

Projeto de aprendizado de máquina e visão computacional que captura os movimentos das mãos pela webcam em tempo real, classifica gestos de notas e acordes usando **Redes Neurais Profundas (DNN)** em PyTorch e reproduz o som correspondente via **FluidSynth** e **MIDI**.

## Como o Projeto Funciona

O sistema separa a detecção espacial da classificação musical e da síntese de áudio para manter baixa latência e evitar combinações excessivas de classes:

1. **Extração de Landmarks (`MediaPipe HandLandmarker`):**
   - Detecta até duas mãos em tempo real e extrai os 21 pontos de articulação `(x, y, z)` de cada mão.
   - Normaliza as coordenadas subtraindo o ponto do pulso (`índice 0`) e dividindo pelo maior valor absoluto (`max_abs`), tornando a entrada invariante à posição e à escala da mão na tela.
   - Opcionalmente inclui distâncias normalizadas envolvendo o polegar para ajudar a diferenciar gestos próximos (como o gesto de `"4"` e `"5"`).

2. **Modelos de Rede Neural Profunda (`PyTorch`):**
   - **Modelo de Notas (`modelo_notas.pth`):** DNN *feedforward* com camadas densas, `BatchNorm1d`, `ReLU` e `Dropout`, treinada para classificar **7 notas naturais** (`0` a `6`: Dó, Ré, Mi, Fá, Sol, Lá, Si).
   - **Modelo de Acordes (`modelo_acordes.pth`):** DNN com a mesma arquitetura, treinada para classificar **4 modificadores de acorde** (`0` a `3`: Maior, Menor, Maior com 7ª e Menor com 7ª).

3. **Lógica de Duas Mãos e Estabilização:**
   - **Mão direita (`Right`):** define a nota fundamental. Se estiver ausente, as notas ativas são encerradas (`note_off`).
   - **Mão esquerda (`Left`):** quando presente, modifica a nota fundamental formando o acorde correspondente (`[N, N+4, N+7]`, `[N, N+3, N+7]`, `[N, N+4, N+7, N+11]` ou `[N, N+3, N+7, N+10]`). Se estiver ausente, toca apenas a nota simples.
   - **Filtro temporal:** aplica uma janela deslizante com contagem de votos e limiar de confiança (`softmax`) para evitar oscilações rápidas entre notas ou acordes.

4. **Saída de Áudio e MIDI (`FluidSynth` + `mido`):**
   - Dispara eventos `note_on` e `note_off` apenas quando há mudança de estado, enviando comandos MIDI (`mido` / `python-rtmidi`) e reproduzindo o áudio diretamente no sistema por meio do `FluidSynth` e de um arquivo *SoundFont* (`.sf2`).

## Estrutura de Arquivos

```text
.
├── hand_landmarker.task      # Modelo oficial de detecção de mãos do MediaPipe
├── FluidR3_GM.sf2            # Arquivo SoundFont (.sf2) usado pelo FluidSynth
├── gestos_notas.csv          # Dataset de coordenadas normalizadas das notas (0-6)
├── gestos_acordes.csv        # Dataset de coordenadas normalizadas dos acordes (0-3)
├── modelo_notas.pth          # Pesos treinados da DNN de notas
├── modelo_acordes.pth        # Pesos treinados da DNN de acordes
├── treinar_modelos.py        # Script de treinamento das Redes Neurais Profundas
├── ajustar_csv.py            # Utilitário para reindexar rótulos de acordes para 0-3
├── tocar_gestos.py           # Script principal de inferência em tempo real e áudio
├── requirements.txt          # Dependências Python do projeto
└── README.md
```

## Dependências Necessárias

### 1. Instalar Dependências do Sistema Operacional
Para que o `pyfluidsynth` e o `python-rtmidi` funcionem corretamente, instale as bibliotecas nativas do sistema antes de configurar o ambiente Python:

- **Linux (Debian / Ubuntu / Mint):**
  ```bash
  sudo apt update
  sudo apt install -y fluidsynth libfluidsynth3 libasound2-dev libjack-dev
  ```
- **Windows:**
  - Baixe a distribuição do **FluidSynth** e disponibilize a DLL (`libfluidsynth-3.dll` e dependências da pasta `bin/`) no `PATH` ou na raiz do projeto. Para roteamento MIDI virtual adicional, pode-se utilizar o **loopMIDI**.

### 2. Criar Ambiente Virtual e Instalar `requirements.txt`
Crie e ative um ambiente virtual (`.venv`) na raiz do projeto e instale as dependências listadas no `requirements.txt`:

```bash
python3 -m venv .venv
source .venv/bin/activate   # No Windows (PowerShell/CMD): .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```
Para que o saída de audio funcione corretamente no Linux é necessário instalar:  
`sudo apt install fluidsynth fluid-soundfont-gm`

E copiar o seguinte programa para o diretório do projeto:

`cp /usr/share/sounds/sf2/FluidR3_GM.sf2 ~/caminho_ate_o_projeto/neuracordes/`


## Como Executar

### Passo 1: Coletar os Dados de Gestos (`.csv`)
Execute o script de captura com a webcam para gravar amostras das notas (mão direita) e dos modificadores de acorde (mão esquerda):
- Notas (`0` a `6`): Dó, Ré, Mi, Fá, Sol, Lá, Si.
- Acordes (`1` a `4` na coleta, mapeados para `0` a `3` no treino): Maior, Menor, Maior com 7ª e Menor com 7ª.
- Pressione `q` para encerrar a captura.

Caso os rótulos de acordes tenham sido salvos no intervalo `1`–`4`, execute o ajuste para `0`–`3`:

```bash
python ajustar_csv.py
```

### Passo 2: Treinar os Modelos de Rede Neural Profunda
Treine os modelos de notas (`7` classes) e acordes (`4` classes):

```bash
python treinar_modelos.py
```

Isso gerará `modelo_notas.pth` e `modelo_acordes.pth`.

### Passo 3: Tocar em Tempo Real
Com a webcam conectada e o arquivo `.sf2` disponível, execute o script principal:

```bash
python tocar_gestos.py
```

- Mostre a **mão direita** para tocar a nota correspondente.
- Adicione a **mão esquerda** com o gesto do acorde desejado para tocar o acorde sobre a nota ativa.
- Pressione `q` para encerrar e liberar as notas ativas.

## Próximos Ajustes Planejados
- Refinar a separação entre gestos visualmente semelhantes (como `"4"` e `"5"`).
- Aprimorar a estabilidade da detecção de mão esquerda/direita em diferentes ângulos e iluminações.
- Ajustar parâmetros de latência, sensibilidade e mapeamento musical.