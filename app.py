import streamlit as st
import os
import google.generativeai as genai
from PIL import Image
from dotenv import load_dotenv

# 1. Configuração Inicial
load_dotenv() # Carrega a senha do arquivo .env
chave_api = os.getenv("GEMINI_API_KEY")

if not chave_api:
    st.error("ERRO: Chave da API não encontrada. Verifique o arquivo .env")
    st.stop()

genai.configure(api_key=chave_api)

# 2. Configuração do Modelo (O Cérebro)
generation_config = {
  "temperature": 0.4, # Baixa criatividade, alta precisão médica
  "top_p": 0.95,
  "top_k": 64,
  "max_output_tokens": 8192,
}

model = genai.GenerativeModel(
  model_name="gemini-2.5-flash", # Modelo rápido e multimodal (vê imagens)
  generation_config=generation_config,
)

# 3. Interface Visual (Streamlit)
st.set_page_config(page_title="IA Radiologista", page_icon="🩻")

st.title("🩻 Análise de Raio-X Assistida por IA")
st.write("Faça upload de uma imagem de Raio-X de tórax para análise preliminar.")

uploaded_file = st.file_uploader("Escolha uma imagem de Raio-X (JPG, PNG)", type=["jpg", "jpeg", "png"])

# 4. A Lógica da Análise
if uploaded_file is not None:
    # Exibe a imagem na tela
    image = Image.open(uploaded_file)
    st.image(image, caption='Raio-X Carregado', use_container_width=True)
    
    if st.button("🔍 Analisar Imagem"):
        with st.spinner('A IA está analisando os padrões visuais...'):
            try:
                # O Prompt (O pedido para a IA)
                prompt_medico = """
                Você é um assistente especialista em radiologia diagnóstica.
                Analise esta imagem de Raio-X de tórax com extrema atenção.
                
                Sua tarefa é identificar padrões visuais que indiquem patologias, focando em:
                1. Opacidades pulmonares (indicativo de Pneumonia/COVID).
                2. Nódulos ou massas (indicativo de Tumores).
                3. Consolidações ou derrames pleurais.
                
                Saída esperada:
                - Resumo dos achados visuais (ex: "Pulmão direito apresenta opacidade no lobo inferior").
                - Probabilidade estimada (Baixa/Média/Alta) para Pneumonia ou Anomalias.
                - ALERTA: Sempre adicione um aviso de que isso não substitui um médico real.
                """
                
                # Envia imagem e texto para o Gemini
                response = model.generate_content([prompt_medico, image])
                
                # Mostra o resultado
                st.subheader("📋 Relatório da IA")
                st.markdown(response.text)
                
            except Exception as e:
                st.error(f"Ocorreu um erro na análise: {e}")

# Rodapé
st.markdown("---")
st.caption("Aviso: Esta ferramenta é um protótipo para fins acadêmicos. Não use para autodiagnóstico.")