"""Ejemplo de mejora (CP3): ajuste fino con LoRA.

Es solo una de las opciones posibles; la mejora del proyecto se acuerda con el profesor
(ajuste fino, prompts, RAG, datos, destilación, etc.). Si no usan LoRA, pueden borrar este archivo.

Requiere: pip install torch transformers peft datasets accelerate
Ejecuten en Colab o en una GPU. Los pesos resultantes NO se suben al repositorio:
publíquenlos en Hugging Face y pongan el enlace en el README.
"""


def train_lora(base_model: str, train_dataset, output_dir: str = "outputs/lora",
               r: int = 8, alpha: int = 16, lr: float = 2e-4, epochs: int = 3):
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
    from peft import LoraConfig, get_peft_model

    tokenizer = AutoTokenizer.from_pretrained(base_model)  # noqa: F841 (úsenlo al tokenizar)
    model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto")
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05,
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    args = TrainingArguments(output_dir=output_dir, learning_rate=lr, num_train_epochs=epochs,
                             per_device_train_batch_size=4, logging_steps=10, save_strategy="epoch")
    # TODO: tokenizar train_dataset y definir el data_collator según la tarea
    Trainer(model=model, args=args, train_dataset=train_dataset).train()
    model.save_pretrained(output_dir)
    return output_dir
