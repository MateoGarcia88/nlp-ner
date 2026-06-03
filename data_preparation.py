import torch
from transformers import AutoTokenizer

def main():
    print("=== Fase 1: Preprocesamiento y Alineación de Etiquetas ===\n")
    
    # Utilizaremos BETO, un modelo fundacional entrenado específicamente para español
    model_checkpoint = "dccuchile/bert-base-spanish-wwm-cased"
    print(f"Cargando tokenizador de: {model_checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

    # Definición del esquema de etiquetas BIO para nuestro dominio
    label_list = ["O", "B-TECH", "I-TECH", "B-YOE", "I-YOE", "B-METH", "I-METH"]
    label_to_id = {l: i for i, l in enumerate(label_list)}

    # Vector W (Secuencia de palabras original, dimensión N)
    words = ["Buscamos", "un", "desarrollador", "con", "3", "años", "de", "experiencia", "en", "React", "y", "Scrum"]
    
    # Vector Y (Etiquetas correspondientes, dimensión N)
    labels = ["O", "O", "O", "O", "B-YOE", "I-YOE", "I-YOE", "I-YOE", "O", "B-TECH", "O", "B-METH"]

    print(f"\nVector W (N={len(words)}): {words}")
    print(f"Vector Y (N={len(labels)}): {labels}")

    def align_labels_with_tokens(labels, word_ids):
        """
        Mapea el vector Y de tamaño N a un vector Y' de tamaño M.
        Resuelve la expansión de dimensionalidad introducida por WordPiece.
        """
        new_labels = []
        current_word = None
        for word_id in word_ids:
            if word_id is None:
                # Tokens especiales ([CLS], [SEP]) reciben -100 para ser ignorados
                new_labels.append(-100)
            elif word_id != current_word:
                # Inicio de una nueva palabra: asignamos la etiqueta original
                new_labels.append(label_to_id[labels[word_id]])
                current_word = word_id
            else:
                # Sub-tokens subsecuentes de la misma palabra reciben -100
                new_labels.append(-100)
        return new_labels

    # Vector T (Secuencia de sub-tokens, dimensión M >= N)
    tokenized_input = tokenizer(
        words, 
        is_split_into_words=True,
        truncation=True
    )

    # Extraemos el mapeo T -> W
    word_ids = tokenized_input.word_ids()
    
    # Calculamos Y'
    aligned_labels_ids = align_labels_with_tokens(labels, word_ids)
    
    # Extraemos los tokens en formato legible
    tokens = tokenizer.convert_ids_to_tokens(tokenized_input["input_ids"])
    
    print(f"\nVector T (M={len(tokens)}): {tokens}")
    print(f"Word IDs (Mapeo T -> W): {word_ids}")
    print(f"\nVector Y' (Alineado para Inferencia/Loss, M={len(aligned_labels_ids)}):")
    print(aligned_labels_ids)
    
    print("\nVisualización final de la alineación para el entrenamiento:")
    print("-" * 40)
    for token, word_id, label_id in zip(tokens, word_ids, aligned_labels_ids):
        label_str = "-100 (Ignorado por CrossEntropy)" if label_id == -100 else f"{label_id} ({label_list[label_id]})"
        print(f"{token:<15} -> {label_str}")

if __name__ == "__main__":
    main()
