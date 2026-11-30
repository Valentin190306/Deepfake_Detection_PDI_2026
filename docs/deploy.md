# Deploy de la demo web

Cómo levantar la demo (`src/app.py`) y publicarla en internet con ngrok. El
detalle de todos los parámetros está en [predict.md](predict.md).

## 1. Requisitos

- Entorno del proyecto instalado (`requirements.txt`, que ya incluye `gradio`).
- Pesos de TruFor en `third_party/trufor/`.
- Checkpoint del clasificador en `runs/swin_full/best.pt` y su `_meta.json` en
  `cache/imd/raw__s384__ms1000/`.
- (Opcional) Imágenes de ejemplo en `ejemplos/autenticas/` y `ejemplos/manipuladas/`.

## 2. Levantar la demo en local

```bash
python src/app.py --auth
```

- La demo queda en <http://localhost:7860>.
- El usuario es `demo`. La contraseña se genera al arrancar y se imprime en la
  consola. Para usar una contraseña fija, arrancá con `--password <clave>`.

## 3. Publicarla con ngrok

ngrok abre un túnel saliente, así que no hace falta abrir puertos en el router.

**Configuración (una sola vez)**

```bash
# instalar el agente de Linux (también sirve dentro de WSL)
curl -sSL -o /tmp/ngrok.tgz https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.tgz
tar -xzf /tmp/ngrok.tgz -C ~/.local/bin

# token: está en el dashboard de ngrok.com, en "Your Authtoken"
ngrok config add-authtoken <TOKEN>
```

Para tener un link que no cambie, creá el dominio gratis en el dashboard, en la
sección *Domains*. Queda algo como `algo-algo.ngrok-free.app`.

**Cada vez que se use**, en dos terminales:

```bash
python src/app.py --auth
ngrok http 7860 --url=https://algo-algo.ngrok-free.app
```

Los visitantes entran por `https://algo-algo.ngrok-free.app`. La primera vez,
ngrok muestra una página de aviso: hay que tocar *Visit Site*.

**Al terminar:** Ctrl+C en las dos terminales. Con el túnel cortado, no queda
nada expuesto.

## 4. Si algo falla

- **Plan B sin internet:** abrir <http://localhost:7860> en la notebook.
- **El wifi del lugar bloquea el túnel:** usar el hotspot del celular.
- **Para probar que funciona desde afuera:** abrir el link en el celular con
  datos móviles.
