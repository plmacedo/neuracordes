import pandas as pd

caminho_csv = 'gestos_acordes.csv'

try:
    # Carrega o dataset
    df = pd.read_csv(caminho_csv)

    print("Rótulos únicos antes do ajuste:", df.iloc[:, 0].unique())

    # Subtrai 1 de todos os rótulos para deslocar de (1, 2, 3, 4) para (0, 1, 2, 3)
    # Se os seus rótulos forem exatamente 1, 2, 3, 4, isso resolve perfeitamente.
    df.iloc[:, 0] = df.iloc[:, 0] - 1

    print("Rótulos únicos após o ajuste:", df.iloc[:, 0].unique())

    # Salva o arquivo corrigido
    df.to_csv(caminho_csv, index=False)
    print(f"\nSucesso! O arquivo '{caminho_csv}' foi reajustado para o intervalo 0-3.")

except FileNotFoundError:
    print(f"[Erro] O arquivo '{caminho_csv}' não foi encontrado na pasta.")
except Exception as e:
    print(f"[Erro inesperado] {e}")