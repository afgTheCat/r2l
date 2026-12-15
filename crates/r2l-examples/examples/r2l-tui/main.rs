use std::sync::mpsc::{Receiver, Sender};
use std::{io, sync::mpsc};

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind};
use r2l::{
    OnPolicyControlEndpoint, OnPolicyControlHandle, PPOBuilder, RolloutReport, TrainingLimit,
};
use r2l_core::error::Result;
use r2l_examples::EventBox;
use r2l_gym::GymEnv;
use ratatui::layout::Alignment;
use ratatui::widgets::Paragraph;
use ratatui::{
    DefaultTerminal, Frame,
    buffer::Buffer,
    layout::{Constraint, Layout, Rect},
    style::{Color, Style, Stylize},
    symbols::{self, border},
    text::Line,
    widgets::{Axis, Block, Borders, Chart, Dataset, Gauge, GraphType, Row, Table, Widget},
};

const ENV_NAME: &str = "Pendulum-v1";

#[derive(Debug)]
struct App {
    exit: bool,
    latest_update: Option<RolloutReport>,
    rx: Receiver<EventBox>,
    ppo_control: OnPolicyControlHandle,
    best_update: Option<RolloutReport>,
    average_rollout_rewards: Vec<(f64, f64)>,
    total_rollouts: usize,
    current_rollout: usize,
}

impl Widget for &App {
    fn render(self, area: Rect, buf: &mut Buffer)
    where
        Self: Sized,
    {
        if let Some(latest_update) = &self.latest_update {
            let horizontal_area = Layout::vertical([
                Constraint::Percentage(40),
                Constraint::Percentage(10),
                Constraint::Percentage(50),
            ]);
            let [statistics_area, progress_bar_area, chart_area] = horizontal_area.areas(area);
            App::draw_statistics(
                statistics_area,
                buf,
                latest_update,
                self.best_update.as_ref(),
            );
            let progress = self.current_rollout as f64 / self.total_rollouts as f64;
            App::draw_progress_bar(progress_bar_area, buf, progress);
            self.draw_chart(chart_area, buf);
        } else {
            let [_, middle, _] = Layout::vertical([
                Constraint::Percentage(50),
                Constraint::Length(1),
                Constraint::Percentage(50),
            ])
            .areas(area);
            Paragraph::new("Waiting for progress report")
                .alignment(Alignment::Center)
                .render(middle, buf);
        }
    }
}

impl App {
    fn new(
        total_rollouts: usize,
        rx: Receiver<EventBox>,
        ppo_control: OnPolicyControlHandle,
    ) -> Self {
        Self {
            total_rollouts,
            rx,
            best_update: None,
            latest_update: None,
            average_rollout_rewards: vec![],
            current_rollout: 0,
            exit: false,
            ppo_control,
        }
    }

    fn run(mut self, terminal: &mut DefaultTerminal) -> io::Result<()> {
        while !self.exit {
            terminal.draw(|frame| self.draw(frame))?;
            let event = self.rx.recv().map_err(io::Error::other)?;
            event
                .downcast::<RolloutReport>()
                .map(|progress| {
                    self.current_rollout = progress.rollout.rollout_idx;
                    self.handle_progress(*progress);
                })
                .or_else(|event| {
                    event.downcast::<KeyEvent>().map(|key_event| {
                        self.handle_events(*key_event);
                    })
                })
                .unwrap_or_else(|_| unreachable!("Unknown event type received"));
            terminal.draw(|frame| self.draw(frame))?;
        }
        Ok(())
    }

    fn handle_progress(&mut self, progress: RolloutReport) {
        if let Some(reward) = progress.rollout.average_reward {
            self.average_rollout_rewards
                .push((progress.rollout.rollout_idx as f64, f64::from(reward)));
            if self
                .best_update
                .as_ref()
                .and_then(|best| best.rollout.average_reward)
                .is_none_or(|best| reward > best)
            {
                self.best_update = Some(progress.clone());
            }
        }
        self.latest_update = Some(progress);
    }

    fn draw(&self, frame: &mut Frame) {
        frame.render_widget(self, frame.area());
    }

    fn handle_events(&mut self, key_event: crossterm::event::KeyEvent) {
        if key_event.kind == KeyEventKind::Press {
            self.handle_key_event(key_event);
        }
    }

    // maybe something more eventually
    fn handle_key_event(&mut self, key_event: KeyEvent) {
        if let KeyCode::Char('q') = key_event.code {
            let _ = self.ppo_control.stop_training();
            self.exit();
        }
    }

    fn exit(&mut self) {
        self.exit = true;
    }

    fn ppo_progress_to_table<'a>(result: &'a RolloutReport, name: &'a str) -> Table<'a> {
        let block = Block::bordered().title(name).border_set(border::THICK);
        let widths = [Constraint::Percentage(50), Constraint::Percentage(50)];
        let r2l::LearningStats::PPO(ppo_progress) = &result.learning else {
            unreachable!("PPO training always produces PPO statistics")
        };
        let entropy_loss = ppo_progress.entropy_loss();
        let value_loss = ppo_progress.value_loss();
        let policy_loss = ppo_progress.policy_loss();
        let clip_fraction = ppo_progress.clip_fraction();
        let rows = vec![
            // Row::new(vec!["approx_kl".into(), ppo_progress.approx_kl.to_string()]),
            Row::new(vec![
                "Average reward".into(),
                result
                    .rollout
                    .average_reward
                    .map_or_else(|| "n/a".into(), |reward| reward.to_string()),
            ]),
            Row::new(vec!["Clip fraction".into(), clip_fraction.to_string()]),
            Row::new(vec![
                "Clip range".into(),
                ppo_progress.clip_range.to_string(),
            ]),
            Row::new(vec!["Policy gradient loss".into(), policy_loss.to_string()]),
            Row::new(vec!["Entropy loss".into(), entropy_loss.to_string()]),
            Row::new(vec!["Value loss".into(), value_loss.to_string()]),
            // Row::new(vec!["explained_variance".into(), "to be added".to_string()]),
            Row::new(vec![
                "Learning rate".into(),
                ppo_progress.learning_rate.to_string(),
            ]),
            Row::new(vec![
                "Standard deviation".into(),
                ppo_progress.std.map_or_else(
                    || "n/a".to_string(),
                    |standard_deviation| standard_deviation.to_string(),
                ),
            ]),
        ];
        Table::new(rows, widths).block(block)
    }

    fn draw_statistics(
        statistics_area: Rect,
        buf: &mut Buffer,
        latest_update: &RolloutReport,
        best_update: Option<&RolloutReport>,
    ) {
        let vertical_area =
            Layout::horizontal([Constraint::Percentage(50), Constraint::Percentage(50)]);
        let [latest_stat_area, best_stat_area] = vertical_area.areas(statistics_area);
        Self::ppo_progress_to_table(latest_update, "Latest update").render(latest_stat_area, buf);
        if let Some(best_update) = best_update {
            Self::ppo_progress_to_table(best_update, "Best update").render(best_stat_area, buf);
        }
    }

    fn draw_chart(&self, chart_area: Rect, buf: &mut Buffer) {
        let rewards = &self.average_rollout_rewards;
        if rewards.is_empty() {
            Line::from("Waiting for data to render").render(chart_area, buf);
        } else {
            let x_bounds = [0., self.current_rollout as f64];
            let y_bounds = [
                rewards
                    .iter()
                    .fold(f64::INFINITY, |acc, (_, elem)| f64::min(acc, *elem)),
                rewards
                    .iter()
                    .fold(-f64::INFINITY, |acc, (_, elem)| f64::max(acc, *elem)),
            ];
            let labels = [
                format!("{:.2}", y_bounds[0]).bold(),
                format!("{:.2}", y_bounds[0] + (y_bounds[1] - y_bounds[0]) / 2.).bold(),
                format!("{:.2}", y_bounds[1]).bold(),
            ];
            let dataset = vec![
                Dataset::default()
                    .marker(symbols::Marker::Braille)
                    .style(Style::new().fg(Color::Blue))
                    .graph_type(GraphType::Line)
                    .data(rewards),
            ];
            let chart = Chart::new(dataset)
                .block(
                    Block::default()
                        .title("Average rewards per rollout")
                        .borders(Borders::ALL),
                )
                .x_axis(
                    Axis::default()
                        .bounds(x_bounds)
                        .style(Style::default().gray()), // .bounds(x_bounds),
                )
                .y_axis(
                    Axis::default()
                        .style(Style::default().gray())
                        .bounds(y_bounds)
                        .labels(labels),
                )
                .hidden_legend_constraints((Constraint::Ratio(1, 2), Constraint::Ratio(1, 2)));
            chart.render(chart_area, buf);
        }
    }

    fn draw_progress_bar(pb_area: Rect, buf: &mut Buffer, progress: f64) {
        let block = Block::bordered()
            .title(Line::from(" Learning Progress "))
            .border_set(border::THICK);
        let progress_bar = Gauge::default()
            .gauge_style(Style::default().fg(Color::Green))
            .block(block)
            .label(format!("Progress: {:.2}%", progress * 100_f64))
            .ratio(progress);
        progress_bar.render(pb_area, buf);
    }
}

fn handle_input_events(tx: mpsc::Sender<EventBox>) {
    std::thread::spawn(move || {
        loop {
            match crossterm::event::read() {
                Ok(crossterm::event::Event::Key(key_event)) => {
                    if tx.send(Box::new(key_event)).is_err() {
                        break;
                    }
                }
                Ok(_) => {}
                Err(error) => {
                    eprintln!("failed to read terminal event: {error}");
                    break;
                }
            }
        }
    });
}

fn train_ppo(
    ppo_builder: PPOBuilder<GymEnv>,
    tx: Sender<RolloutReport>,
    control_endpoint: OnPolicyControlEndpoint,
) -> anyhow::Result<()> {
    let mut ppo = ppo_builder
        .with_result_sender(tx)
        .with_control(control_endpoint)
        .build()?;
    ppo.train()?;
    Ok(())
}

fn ppo_builder(total_rollouts: usize) -> Result<PPOBuilder<GymEnv>> {
    Ok(PPOBuilder::gym(ENV_NAME, 4)?
        .with_candle(r2l::CandleDeviceConfig::Cpu)
        .with_execution_mode(r2l::SamplerExecutionMode::MultiThreaded)
        .with_clip_range(0.2)
        .with_entropy_coefficient(0.)
        .with_lambda(0.95)
        .with_gamma(0.9)
        .with_learning_rate(0.001)
        .with_rollout_steps(1024)
        .with_total_epochs(10)
        .with_training_limit(TrainingLimit::rollouts(total_rollouts))
        .with_log_progress(false))
}

fn adapt_ppo_events(update_rx: Receiver<RolloutReport>, tx_to_updates: Sender<EventBox>) {
    std::thread::spawn(move || {
        while let Ok(update) = update_rx.recv() {
            if tx_to_updates.send(Box::new(update)).is_err() {
                break;
            }
        }
    });
}

fn main() -> io::Result<()> {
    let (event_tx, event_rx) = mpsc::channel();
    let (update_tx, update_rx) = mpsc::channel();
    handle_input_events(event_tx.clone());
    adapt_ppo_events(update_rx, event_tx.clone());
    let total_rollouts = 30;
    let (control_endpoint, control_handle) = OnPolicyControlEndpoint::channel();
    let ppo_builder = ppo_builder(total_rollouts).map_err(io::Error::other)?;
    std::thread::spawn(
        move || match train_ppo(ppo_builder, update_tx, control_endpoint) {
            Ok(()) => {}
            Err(err) => {
                eprintln!("ppo was not trained normally, err: {err}");
            }
        },
    );
    let mut terminal = ratatui::init();
    let app_result = App::new(total_rollouts, event_rx, control_handle).run(&mut terminal);
    ratatui::restore();
    app_result
}
