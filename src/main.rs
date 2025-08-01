use rand::Rng;
use std::collections::HashMap;

// Discrétisation de l'espace d'état
const BUCKETS: [usize; 4] = [10, 10, 10, 10]; // nb de "cases" pour chaque dimension
const LOWER_BOUNDS: [f64; 4] = [-2.4, -3.0, -0.5, -2.0];
const UPPER_BOUNDS: [f64; 4] = [2.4, 3.0, 0.5, 2.0];

// Hyperparamètres
const ALPHA: f64 = 0.1;        // taux d'apprentissage
const GAMMA: f64 = 0.99;       // facteur d'escompte
const EPSILON: f64 = 0.1;      // exploration (epsilon-greedy)
const EPISODES: usize = 1000;

// Type pour représenter un état discrétisé
type State = (usize, usize, usize, usize);
type QTable = HashMap<State, [f64; 2]>; // Q[s][a]

// Environnement simplifié CartPole
struct CartPole {
    state: [f64; 4],
}

impl CartPole {
    fn new() -> Self {
        Self {
            state: [0.0; 4],
        }
    }

    fn reset(&mut self) -> [f64; 4] {
        // Réinitialiser avec un petit bruit
        let mut rng = rand::thread_rng();
        self.state = [
            rng.gen_range(-0.05..0.05),
            rng.gen_range(-0.05..0.05),
            rng.gen_range(-0.05..0.05),
            rng.gen_range(-0.05..0.05),
        ];
        self.state
    }

    fn step(&mut self, action: usize) -> ([f64; 4], f64, bool) {
        let f = if action == 1 { 1.0 } else { -1.0 };
        let x = self.state[0];
        let x_dot = self.state[1];
        let theta = self.state[2];
        let theta_dot = self.state[3];

        const GRAVITY: f64 = 9.8;
        const MASSCART: f64 = 1.0;
        const MASSPOLE: f64 = 0.1;
        const LENGTH: f64 = 0.5; // half-pole length
        const FORCE_MAG: f64 = 10.0;
        const DT: f64 = 0.02;

        let total_mass = MASSCART + MASSPOLE;
        let polemass_length = MASSPOLE * LENGTH;
        let force = f * FORCE_MAG;
        let cos_theta = theta.cos();
        let sin_theta = theta.sin();

        let temp = (force + polemass_length * theta_dot.powi(2) * sin_theta) / total_mass;
        let theta_acc = (GRAVITY * sin_theta - cos_theta * temp)
            / (LENGTH * (4.0 / 3.0 - MASSPOLE * cos_theta.powi(2) / total_mass));
        let x_acc = temp - polemass_length * theta_acc * cos_theta / total_mass;

        // Mise à jour
        let mut new_x = x + DT * x_dot;
        let mut new_x_dot = x_dot + DT * x_acc;
        let mut new_theta = theta + DT * theta_dot;
        let mut new_theta_dot = theta_dot + DT * theta_acc;

        self.state = [new_x, new_x_dot, new_theta, new_theta_dot];

        // Terminer si hors limites
        let done = new_x < -2.4
            || new_x > 2.4
            || new_theta < -12.0 * 2.0 * std::f64::consts::PI / 360.0
            || new_theta > 12.0 * 2.0 * std::f64::consts::PI / 360.0;

        let reward = 1.0;
        (self.state, reward, done)
    }
}

// Discrétiser un état continu
fn discretize(state: [f64; 4]) -> State {
    let mut obs = [0; 4];
    for i in 0..4 {
        let scaled = (state[i] - LOWER_BOUNDS[i]) / (UPPER_BOUNDS[i] - LOWER_BOUNDS[i]);
        let bucket = (scaled * BUCKETS[i] as f64) as usize;
        obs[i] = bucket.clamp(0, BUCKETS[i] - 1);
    }
    (obs[0], obs[1], obs[2], obs[3])
}

fn main() {
    let mut q_table: QTable = HashMap::new();
    let mut env = CartPole::new();
    let mut rng = rand::thread_rng();

    // Entraînement
    for episode in 0..EPISODES {
        let mut state = env.reset();
        let mut done = false;
        let mut step_count = 0;

        while !done && step_count < 500 {
            let discrete_state = discretize(state);

            // Initialiser Q[s] si nécessaire
            q_table.entry(discrete_state).or_insert([0.0, 0.0]);

            // Epsilon-greedy
            let action = if rng.r#gen::<f64>() < EPSILON {
                rng.gen_range(0..2)
            } else {
                let q_vals = q_table[&discrete_state];
                if q_vals[0] > q_vals[1] { 0 } else { 1 }
            };

            let (next_state, reward, done) = env.step(action);
            let next_discrete = discretize(next_state);
            q_table.entry(next_discrete).or_insert([0.0, 0.0]);

            // Q-learning update
            let best_next_q = q_table[&next_discrete].iter().max_by(|a, b| a.total_cmp(b)).unwrap();
            let td_target = reward + GAMMA * best_next_q;
            let td_error = td_target - q_table[&discrete_state][action];
            let mut q_vals = q_table[&discrete_state];
            q_vals[action] += ALPHA * td_error;
            q_table.insert(discrete_state, q_vals);

            state = next_state;
            step_count += 1;
        }

        if episode % 100 == 0 {
            println!("Épisode {}: {} pas", episode, step_count);
        }
    }

    // Test (évaluation)
    println!("\nÉvaluation de l'agent entraîné...");
    for eval in 0..5 {
        let mut state = env.reset();
        let mut done = false;
        let mut steps = 0;

        while !done && steps < 500 {
            let discrete_state = discretize(state);
            let q_vals = q_table.get(&discrete_state).unwrap_or(&[0.0, 0.0]);
            let action = if q_vals[0] > q_vals[1] { 0 } else { 1 };

            let (next_state, _, done) = env.step(action);
            state = next_state;
            steps += 1;
        }
        println!("Évaluation {}: {} pas", eval + 1, steps);
    }
}