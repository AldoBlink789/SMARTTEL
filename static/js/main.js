
/* ==========================================
   SMARTTEL - SISTEMA PRINCIPAL
   Frontend conectado con Flask y SQLite
========================================== */

const $ = (selector) => document.querySelector(selector);

const API = {
  resumen: '/api/resumen',
  clientes: '/api/clientes?limite=1500',
  metricas: '/api/metricas',
  prediccion: '/api/predecir-churn'
};

let smarttelClients = [];
let churnChart = null;


// ==========================================
// 1. PANTALLA DE INTRODUCCIÓN
// ==========================================

const intro = $('#intro');
const enterBtn = $('#enterBtn');

function hideIntro() {
  intro?.classList.add('hide');
}

enterBtn?.addEventListener('click', hideIntro);

window.addEventListener('load', () => {
  setTimeout(hideIntro, 4200);
});


// ==========================================
// 2. MENÚ LATERAL
// ==========================================

const drawer = $('#drawer');
const shade = $('#drawerShade');

function toggleDrawer(open) {
  if (!drawer || !shade) return;

  drawer.classList.toggle('open', open);
  shade.classList.toggle('show', open);
  drawer.setAttribute('aria-hidden', String(!open));
}

$('#menuToggle')?.addEventListener('click', () => {
  toggleDrawer(true);
});

$('#closeDrawer')?.addEventListener('click', () => {
  toggleDrawer(false);
});

shade?.addEventListener('click', () => {
  toggleDrawer(false);
});

drawer?.querySelectorAll('a').forEach(link => {
  link.addEventListener('click', () => toggleDrawer(false));
});


// ==========================================
// 3. CAMBIO DE TEMA
// ==========================================

document.querySelectorAll('.mode-dot').forEach(button => {
  button.addEventListener('click', () => {
    document.body.classList.remove('red-mode', 'black-mode');
    document.body.classList.add(button.dataset.mode);

    document.querySelectorAll('.mode-dot').forEach(dot => {
      dot.classList.toggle('active', dot === button);
    });
  });
});


// ==========================================
// 4. SEGURIDAD PARA MOSTRAR TEXTO
// ==========================================

function escapeHTML(value) {
  return String(value ?? '').replace(/[&<>"']/g, char => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#039;'
  })[char]);
}


// ==========================================
// 5. TABLA DE CLIENTES
// ==========================================

function renderClients(rows) {
  const body = $('#clientRows');

  if (!body) return;

  if (!rows.length) {
    body.innerHTML = `
      <tr>
        <td colspan="5">No se encontraron clientes.</td>
      </tr>
    `;

    $('#clientCount').textContent = '0 REGISTROS';
    return;
  }

  body.innerHTML = rows.map(client => {
    const abandoned = Number(client.se_fue) === 1;

    const id = escapeHTML(client.id_cliente);
    const age = escapeHTML(client.edad ?? '—');
    const plan = escapeHTML(client.tipo_plan ?? '—');

    const bill = Number(client.monto_factura);

    const billText = Number.isFinite(bill)
      ? `S/ ${bill.toFixed(2)}`
      : '—';

    const status = abandoned ? 'ABANDONÓ' : 'ACTIVO';
    const statusClass = abandoned ? 'risk' : 'active';

    return `
      <tr>
        <td>${id}</td>
        <td>${age}</td>
        <td>${plan}</td>
        <td>${billText}</td>
        <td>
          <span class="status-pill ${statusClass}">
            ${status}
          </span>
        </td>
      </tr>
    `;
  }).join('');

  $('#clientCount').textContent =
    `${rows.length.toLocaleString('es-PE')} REGISTROS`;
}


// ==========================================
// 6. BUSCADOR DE CLIENTES
// ==========================================

$('#clientSearch')?.addEventListener('input', event => {
  const query = event.target.value.trim().toLowerCase();

  const filtered = smarttelClients.filter(client => {
    const id = String(client.id_cliente ?? '').toLowerCase();
    const plan = String(client.tipo_plan ?? '').toLowerCase();

    return id.includes(query) || plan.includes(query);
  });

  renderClients(filtered);
});


// ==========================================
// 7. GRÁFICO DE ABANDONO
// ==========================================

function createChurnChart(active, abandoned) {
  const canvas = $('#churnChart');

  if (!canvas || !window.Chart) return;

  if (churnChart) {
    churnChart.destroy();
  }

  churnChart = new Chart(canvas, {
    type: 'doughnut',

    data: {
      labels: ['Activos', 'Abandonaron'],

      datasets: [{
        data: [active, abandoned],

        backgroundColor: [
          '#66545e',
          '#a51f3e'
        ],

        borderWidth: 0,
        hoverOffset: 7
      }]
    },

    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: '76%',

      plugins: {
        legend: {
          display: false
        },

        tooltip: {
          callbacks: {
            label: context => {
              const total = active + abandoned;

              const percentage = total
                ? (context.raw / total * 100).toFixed(1)
                : 0;

              return `${context.label}: ${percentage}%`;
            }
          }
        }
      }
    }
  });
}


// ==========================================
// 8. CARGAR RESUMEN DEL NEGOCIO
// ==========================================

async function loadSummary() {
  const response = await fetch(API.resumen);

  if (!response.ok) {
    throw new Error('No se pudo cargar el resumen.');
  }

  const data = await response.json();

  $('#totalClients').textContent =
    Number(data.total_clientes ?? 0).toLocaleString('es-PE');

  if (data.tasa_fuga != null) {
    $('#churnRate').innerHTML =
      `${Number(data.tasa_fuga).toFixed(1)}<small>%</small>`;
  }

  if (data.factura_promedio != null) {
    $('#avgBill').textContent =
      `S/ ${Number(data.factura_promedio).toFixed(2)}`;
  }

  if (data.satisfaccion_promedio != null) {
    $('#satisfaction').textContent =
      `${Number(data.satisfaccion_promedio).toFixed(2)}/5`;
  }

  createChurnChart(
    Number(data.clientes_activos ?? 0),
    Number(data.clientes_perdidos ?? 0)
  );
}


// ==========================================
// 9. CARGAR MÉTRICAS DE MACHINE LEARNING
// ==========================================

async function loadMetrics() {
  const response = await fetch(API.metricas);

  if (!response.ok) {
    throw new Error('No se pudieron cargar las métricas.');
  }

  const data = await response.json();

  if (data.disponible === false) {
    console.warn(data.mensaje);
    return;
  }

  const tree = data.arbol_decision ?? {};
  const boost = data.gradient_boosting ?? {};
  const regression = data.arbol_regresion ?? {};
  const kmeans = data.kmeans ?? {};

  if (tree.accuracy_test != null) {
    $('#treeAccuracy').textContent =
      `${(tree.accuracy_test * 100).toFixed(2)}%`;
  }

  if (boost.accuracy_test != null) {
    $('#boostAccuracy').textContent =
      `${(boost.accuracy_test * 100).toFixed(2)}%`;
  }

  if (regression.mae_test != null) {
    $('#regMae').textContent =
      `S/ ${Number(regression.mae_test).toFixed(2)}`;
  }

  if (kmeans.silhouette_test != null) {
    $('#kmeansScore').textContent =
      Number(kmeans.silhouette_test).toFixed(3);
  }
}


// ==========================================
// 10. CARGAR CLIENTES DESDE SQLITE
// ==========================================

async function loadClients() {
  const response = await fetch(API.clientes);

  if (!response.ok) {
    throw new Error('No se pudieron cargar los clientes.');
  }

  const data = await response.json();

  smarttelClients = Array.isArray(data)
    ? data
    : (data.clientes ?? []);

  renderClients(smarttelClients);
}


// ==========================================
// 11. ACTUALIZAR DASHBOARD
// ==========================================

async function loadDashboard() {
  const results = await Promise.allSettled([
    loadSummary(),
    loadMetrics(),
    loadClients()
  ]);

  const names = ['Resumen', 'Métricas', 'Clientes'];

  results.forEach((result, index) => {
    if (result.status === 'rejected') {
      console.error(
        `SMARTTEL - Error en ${names[index]}:`,
        result.reason
      );
    }
  });
}

loadDashboard();


// ==========================================
// 12. FORMULARIO DE PREDICCIÓN
// ==========================================

$('#predictionForm')?.addEventListener('submit', async event => {
  event.preventDefault();

  const form = event.currentTarget;
  const result = $('#predictionResult');

  const data = Object.fromEntries(
    new FormData(form).entries()
  );

  result.innerHTML = `
    <span class="result-placeholder">
      ANALIZANDO DATOS...
    </span>
  `;

  try {
    const response = await fetch(API.prediccion, {
      method: 'POST',

      headers: {
        'Content-Type': 'application/json'
      },

      body: JSON.stringify(data)
    });

    const prediction = await response.json();

    if (!response.ok) {
      throw new Error(
        prediction.error ?? 'Error al realizar la predicción.'
      );
    }

    const abandoned = Number(
      prediction.prediccion ??
      prediction.churn ??
      prediction.riesgo
    ) === 1;

    const probability = prediction.probabilidad != null
      ? ` · Probabilidad: ${(Number(prediction.probabilidad) * 100).toFixed(1)}%`
      : '';

    result.innerHTML = `
      <span class="${abandoned ? 'result-risk' : 'result-safe'}">
        ${abandoned
          ? '⚠ CLIENTE CON RIESGO DE ABANDONO'
          : '✳ CLIENTE SIN RIESGO DETECTADO'}
        ${probability}
      </span>
    `;

  } catch (error) {
    console.error('Error de predicción:', error);

    result.innerHTML = `
      <span class="result-placeholder">
        ${escapeHTML(error.message)}
      </span>
    `;
  }
});




// ==========================================
// 13. CHATBOT SMARTTEL CON GEMINI
// ==========================================

// Historial de conversación
let chatHistory = [];

// Estado del chatbot
let chatLoading = false;


// ----------------------------------------
// AGREGAR MENSAJES A LA INTERFAZ
// ----------------------------------------

function addChatMessage(message, type) {

  const chat = $('#chatWindow');

  if (!chat) return null;

  const bubble = document.createElement('div');

  bubble.className = `chat-message ${type}`;
  bubble.textContent = message;

  chat.appendChild(bubble);

  chat.scrollTop = chat.scrollHeight;

  return bubble;
}


// ----------------------------------------
// ESTADO DE CARGA DEL CHAT
// ----------------------------------------

function setChatLoading(loading) {

  chatLoading = loading;

  const input = $('#chatInput');
  const submitButton = $('#chatForm button[type="submit"]');

  if (input) {
    input.disabled = loading;
    input.placeholder = loading
      ? 'SMARTTEL está pensando...'
      : 'Escribe tu consulta...';
  }

  if (submitButton) {
    submitButton.disabled = loading;
  }

  document.querySelectorAll('[data-question]').forEach(button => {
    button.disabled = loading;
  });
}


// ----------------------------------------
// ENVIAR MENSAJE A GEMINI
// ----------------------------------------

async function sendChat(message) {

  message = String(message ?? '').trim();

  if (!message || chatLoading) return;

  if (message.length > 2000) {
    addChatMessage(
      'Tu mensaje es demasiado largo. El máximo permitido es de 2000 caracteres.',
      'bot-message'
    );
    return;
  }

  // Mostrar mensaje del usuario
  addChatMessage(message, 'user-message');

  // Mostrar indicador de escritura
  const loadingBubble = addChatMessage(
    'SMARTTEL está escribiendo...',
    'bot-message'
  );

  setChatLoading(true);

  try {

    // Consultar al backend Flask
    const response = await fetch('/api/chatbot', {

      method: 'POST',

      headers: {
        'Content-Type': 'application/json'
      },

      body: JSON.stringify({

        message: message,

        history: chatHistory.slice(-10)

      })

    });

    const data = await response.json();

    // Verificar errores del servidor
    if (!response.ok) {

      throw new Error(
        data.error || 'No se pudo obtener una respuesta.'
      );

    }

    if (!data.respuesta) {

      throw new Error(
        'El asistente no devolvió una respuesta.'
      );

    }

    // Actualizar el indicador con la respuesta
    if (loadingBubble) {
      loadingBubble.textContent = data.respuesta;
    }

    // Guardar conversación para mantener contexto
    chatHistory.push(
      {
        role: 'user',
        content: message
      },
      {
        role: 'model',
        content: data.respuesta
      }
    );

    // Conservar solamente los últimos 10 mensajes
    chatHistory = chatHistory.slice(-10);

    console.log(
      'SMARTTEL - Respuesta generada por:',
      data.modelo
    );

  } catch (error) {

    console.error(
      'SMARTTEL - Error en chatbot:',
      error
    );

    if (loadingBubble) {

      loadingBubble.textContent =
        'No pude procesar tu consulta. ' +
        (error.message || 'Inténtalo nuevamente.');

    }

  } finally {

    setChatLoading(false);

    const input = $('#chatInput');

    if (input) {
      input.focus();
    }

    const chat = $('#chatWindow');

    if (chat) {
      chat.scrollTop = chat.scrollHeight;
    }

  }

}


// ----------------------------------------
// FORMULARIO DEL CHAT
// ----------------------------------------

$('#chatForm')?.addEventListener('submit', event => {

  event.preventDefault();

  const input = $('#chatInput');

  if (!input || chatLoading) return;

  const message = input.value.trim();

  if (!message) return;

  input.value = '';

  sendChat(message);

});


// ----------------------------------------
// PREGUNTAS RÁPIDAS
// ----------------------------------------

document.querySelectorAll('[data-question]').forEach(button => {

  button.addEventListener('click', () => {

    if (chatLoading) return;

    const question = button.dataset.question;

    sendChat(question);

  });

});


// ----------------------------------------
// INICIALIZACIÓN DEL CHATBOT
// ----------------------------------------

console.log('SMARTTEL - Chatbot Gemini preparado.');
console.log('Endpoint: /api/chatbot');


// ==========================================
// 14. CONSOLA DE ESTADO
// ==========================================

console.log('SMARTTEL iniciado correctamente.');
console.log('Conexión con Flask: preparada.');
console.log('Dashboard: inicializando datos reales.');

const facturaForm = document.getElementById("facturaForm");

if (facturaForm) {
    facturaForm.addEventListener("submit", async (event) => {
        event.preventDefault();

        const resultado = document.getElementById("facturaResult");
        const boton = facturaForm.querySelector("button");

        boton.disabled = true;
        boton.textContent = "CALCULANDO...";

        const datos = Object.fromEntries(new FormData(facturaForm).entries());

        for (const campo of [
            "edad", "consumo_datos_mb", "minutos_llamadas",
            "recargas_mes", "velocidad_mbps", "caidas_red_mes",
            "llamadas_soporte", "satisfaccion"
        ]) {
            datos[campo] = Number(datos[campo]);
        }

        try {
            const respuesta = await fetch("/api/predecir-factura", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(datos)
            });

            const data = await respuesta.json();

            if (!respuesta.ok) {
                throw new Error(data.error || "No se pudo realizar la estimación.");
            }

            resultado.innerHTML = `
                <div class="prediction-result">
                    <h3>Factura mensual estimada</h3>
                    <p style="font-size: 2rem; font-weight: bold;">
                        S/ ${Number(data.facturacion_estimada).toFixed(2)}
                    </p>
                    <small>Modelo utilizado: Árbol de regresión</small>
                </div>
            `;
        } catch (error) {
            resultado.textContent = "Error: " + error.message;
        } finally {
            boton.disabled = false;
            boton.textContent = "ESTIMAR FACTURA";
        }
    });
}
