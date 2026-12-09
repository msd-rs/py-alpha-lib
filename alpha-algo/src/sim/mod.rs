// Copyright 2026 MSD-RS Project LiJia
// SPDX-License-Identifier: BSD-2-Clause

pub mod account;
pub mod config;
pub mod market;
pub mod portfolio;

pub use account::{AccountBatch, AccountSnapshot, AccountState, TradeEvents, sim_accounts};
pub use config::{
  ACTION_BUY, ACTION_BUY_NO_CASH, ACTION_BUY_PERCENT, ACTION_KEEP, ACTION_SELL,
  ACTION_SELL_NO_HOLD, ACTION_SELL_PERCENT, ExecMode, FeeRule, FeeSchedule, RiskConfig, SimConfig,
};
pub use market::MarketSlices;
pub use portfolio::PortfolioEngine;

#[cfg(test)]
mod tests {
  use super::*;
  use crate::sim::config::compute_exec_price;

  #[test]
  fn test_sim_accounts_basic_buy_sell_and_unrounded_prices() {
    let prices = [10.33, 10.33, 10.33, 20.45, 20.45, 10.33];
    let ts = [0i64, 1, 2, 3, 4, 5];
    let buy_sig = [1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
    let sell_sig = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0];

    let market = MarketSlices {
      groups: 1,
      bars: 6,
      ts: &ts,
      price: &prices,
      deal_price: &prices,
      fw_price: None,
      limited: None,
      dividend: None,
      transfer_shares: None,
      right_shares: None,
      right_price: None,
      volume: None,
      amount: None,
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut cfg = SimConfig::default();
    cfg.initial_cash = 1500.0;
    cfg.start_bar = 1;

    let mut out_assets = vec![0.0; 6];
    let mut out_ror = vec![0.0; 6];
    let mut out_ror_hold = vec![0.0; 6];
    let mut out_actions = vec![0; 6];
    let mut out_action_shares = vec![0.0; 6];

    let (trades, snap) = sim_accounts(
      &market,
      &cfg,
      &buy_sig,
      &sell_sig,
      &mut out_assets,
      &mut out_ror,
      &mut out_ror_hold,
      &mut out_actions,
      &mut out_action_shares,
    )
    .unwrap();

    assert_eq!(
      out_actions,
      vec![
        ACTION_KEEP,
        ACTION_BUY,
        ACTION_BUY_NO_CASH,
        ACTION_SELL,
        ACTION_SELL_NO_HOLD,
        ACTION_BUY,
      ]
    );
    let expected_assets = [1500.0, 1500.0, 1500.0, 2512.0, 2512.0, 2512.0];
    for (a, e) in out_assets.iter().zip(expected_assets.iter()) {
      assert!((a - e).abs() < 1e-9, "got {a}, expected {e}");
    }
    assert_eq!(snap.shares[0], 200.0);
    assert!((snap.cash[0] - 446.0).abs() < 1e-9);
    assert_eq!(trades.len(), 3); // only actual BUY/SELL fills (bars 1, 3, 5)
  }

  #[test]
  fn test_sim_accounts_corporate_actions_and_fee_and_nan() {
    // Matches test_account_zero_cash_and_fee_consistency semantics:
    // Bar 0: skipped by start_bar=1, Bar 1: buy 100@10 + 5.0 min fee = 1005 -> cash=0
    // Bar 2: right_shares=0.2 @ 8.0 with cash=0 -> affordable=0, cash stays >= 0
    // Bar 3: NaN price (suspended) -> keeps 10.0 mark price, assets stays 1000
    // Bar 4: dividend=0.5, transfer_shares=1.0 (10送10) -> cash += 50, shares = 200, price=5.0 -> assets=1050
    let ts = [0i64, 1, 2, 3, 4];
    let prices = [10.0, 10.0, 10.0, f64::NAN, 5.0];
    let div = [0.0, 0.0, 0.0, 0.0, 0.5];
    let trans = [0.0, 0.0, 0.0, 0.0, 1.0];
    let rs = [0.0, 0.0, 0.2, 0.0, 0.0];
    let rp = [0.0, 0.0, 8.0, 0.0, 0.0];
    let buy_sig = [1.0, 1.0, 0.0, 0.0, 0.0];
    let sell_sig = [0.0; 5];

    let market = MarketSlices {
      groups: 1,
      bars: 5,
      ts: &ts,
      price: &prices,
      deal_price: &prices,
      fw_price: None,
      limited: None,
      dividend: Some(&div),
      transfer_shares: Some(&trans),
      right_shares: Some(&rs),
      right_price: Some(&rp),
      volume: None,
      amount: None,
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut cfg = SimConfig::default();
    cfg.initial_cash = 1005.0;
    cfg.fees = FeeSchedule::new(vec![FeeRule {
      ts: 0,
      commission_buy: 0.001,
      min_commission_buy: 5.0,
      ..Default::default()
    }]);

    let mut out_assets = vec![0.0; 5];
    let mut out_ror = vec![0.0; 5];
    let mut out_ror_hold = vec![0.0; 5];
    let mut out_actions = vec![0; 5];
    let mut out_action_shares = vec![0.0; 5];

    let (_, snap) = sim_accounts(
      &market,
      &cfg,
      &buy_sig,
      &sell_sig,
      &mut out_assets,
      &mut out_ror,
      &mut out_ror_hold,
      &mut out_actions,
      &mut out_action_shares,
    )
    .unwrap();

    assert_eq!(out_actions[1], ACTION_BUY);
    assert_eq!(out_actions[2], ACTION_BUY_NO_CASH);
    assert!((out_assets[3] - 1000.0).abs() < 1e-9);
    assert!((out_assets[4] - 1050.0).abs() < 1e-9);
    assert_eq!(snap.shares[0], 200.0);
    assert!((snap.cash[0] - 50.0).abs() < 1e-9);
    assert!((snap.raw_cost_price[0] - 5.0).abs() < 1e-9);
  }

  #[test]
  fn test_sim_accounts_next_open_and_limit() {
    let ts = [0i64, 1, 2, 3];
    let deal_p = [10.0, 10.0, 10.0, 20.0];
    let close_p = [10.0, 12.0, 15.0, 20.0];
    let buy_sig = [0.0, 1.0, 0.0, 0.0];
    let sell_sig = [0.0, 0.0, 1.0, 0.0];

    let market = MarketSlices {
      groups: 1,
      bars: 4,
      ts: &ts,
      price: &close_p,
      deal_price: &deal_p,
      fw_price: None,
      limited: None,
      dividend: None,
      transfer_shares: None,
      right_shares: None,
      right_price: None,
      volume: None,
      amount: None,
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut cfg = SimConfig::default();
    cfg.initial_cash = 10_000.0;
    cfg.exec_mode = ExecMode::NextOpen;

    let mut out_assets = vec![0.0; 4];
    let mut out_ror = vec![0.0; 4];
    let mut out_ror_hold = vec![0.0; 4];
    let mut out_actions = vec![0; 4];
    let mut out_action_shares = vec![0.0; 4];

    let (_, snap) = sim_accounts(
      &market,
      &cfg,
      &buy_sig,
      &sell_sig,
      &mut out_assets,
      &mut out_ror,
      &mut out_ror_hold,
      &mut out_actions,
      &mut out_action_shares,
    )
    .unwrap();

    // Signal at bar 1 bought at bar 2 open (10.0 -> 1000 shares), marked at bar 2 close (15.0 -> 15000)
    assert!((out_assets[2] - 15_000.0).abs() < 1e-9);
    // Signal at bar 2 sold at bar 3 open (20.0 -> 20000 cash)
    assert!((snap.cash[0] - 20_000.0).abs() < 1e-9);
    assert_eq!(snap.shares[0], 0.0);
  }

  #[test]
  fn test_sim_accounts_next_vwap_and_suspended_nan() {
    let ts = [0i64, 1, 2, 3, 4];
    let deal_p = [10.0, 10.0, 10.5, f64::NAN, 12.0];
    let close_p = [10.0, 11.0, 11.0, f64::NAN, 12.5];
    // Signal at bar 1 buys at bar 2 VWAP=10.5; signal at bar 2 tries bar 3 (NaN -> skipped);
    // signal at bar 3 sells at bar 4 VWAP=12.0.
    let buy_sig = [0.0, 1.0, 1.0, 0.0, 0.0];
    let sell_sig = [0.0, 0.0, 0.0, 1.0, 0.0];

    let market = MarketSlices {
      groups: 1,
      bars: 5,
      ts: &ts,
      price: &close_p,
      deal_price: &deal_p,
      fw_price: None,
      limited: None,
      dividend: None,
      transfer_shares: None,
      right_shares: None,
      right_price: None,
      volume: None,
      amount: None,
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut cfg = SimConfig::default();
    cfg.initial_cash = 10_500.0;
    assert_eq!(cfg.exec_mode, ExecMode::NextVwap);

    let mut out_assets = vec![0.0; 5];
    let mut out_ror = vec![0.0; 5];
    let mut out_ror_hold = vec![0.0; 5];
    let mut out_actions = vec![0; 5];
    let mut out_action_shares = vec![0.0; 5];

    let (trades, snap) = sim_accounts(
      &market,
      &cfg,
      &buy_sig,
      &sell_sig,
      &mut out_assets,
      &mut out_ror,
      &mut out_ror_hold,
      &mut out_actions,
      &mut out_action_shares,
    )
    .unwrap();

    assert_eq!(out_actions[2], ACTION_BUY);
    assert_eq!(out_actions[3], ACTION_KEEP); // suspended bar skipped cleanly
    assert_eq!(out_actions[4], ACTION_SELL);
    assert!((out_assets[2] - 11_000.0).abs() < 1e-9);
    assert!((out_assets[3] - 11_000.0).abs() < 1e-9); // mark preserved on NaN bar
    assert!((snap.cash[0] - 12_000.0).abs() < 1e-9);
    assert_eq!(snap.shares[0], 0.0);
    assert_eq!(trades.len(), 2);
  }

  #[test]
  fn test_portfolio_engine_rebalance_and_sparse_corp_action() {
    let dividend = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]; // bar 2 on group 0 has div=1.0
    let mut engine = PortfolioEngine::new(
      2,
      3,
      10_000.0,
      100,
      0.0,
      0.0,
      FeeSchedule::default(),
      vec![true, true],
      Some(&dividend),
      None,
      None,
    )
    .unwrap();

    let mut out_actions = vec![0; 6];
    let mut out_sh = vec![0.0; 6];
    let mut out_cash = vec![0.0; 3];
    let mut out_assets = vec![0.0; 3];
    let mut out_ror = vec![0.0; 3];

    // Bar 1: rebalance 50%/50% at price 10.0 -> 500 shares each, cash=0
    engine
      .rebalance_step(
        1,
        1,
        &[0.5, 0.5],
        &[10.0, 10.0],
        &[10.0, 10.0],
        None,
        None,
        None,
        None,
        None,
        &mut out_actions,
        &mut out_sh,
        &mut out_cash,
        &mut out_assets,
        &mut out_ror,
      )
      .unwrap();
    assert_eq!(engine.shares, vec![500.0, 500.0]);
    assert!((engine.cash - 0.0).abs() < 1e-9);

    // Bar 2: apply corporate action -> group 0 receives 500 * 1.0 = 500 cash
    engine.apply_corporate_actions(2, Some(&dividend), None, None, None, None, None);
    assert!((engine.cash - 500.0).abs() < 1e-9);
    engine.update_mark_to_market(2, &[9.0, 10.0], &mut out_cash, &mut out_assets, &mut out_ror);
    assert!((out_assets[2] - 10_000.0).abs() < 1e-9);
  }

  #[test]
  fn test_portfolio_engine_holding_rors_and_step_bar() {
    let prices_all = [10.0, 10.0, 12.0, 10.0, 10.0, 10.0];
    let mut engine = PortfolioEngine::new(
      2,
      3,
      10_000.0,
      100,
      0.0,
      0.0,
      FeeSchedule::default(),
      vec![true, true],
      None,
      None,
      None,
    )
    .unwrap();

    let mut out_actions = vec![0; 6];
    let mut out_sh = vec![0.0; 6];
    let mut out_cash = vec![0.0; 3];
    let mut out_assets = vec![0.0; 3];
    let mut out_ror = vec![0.0; 3];

    let sell_all = [0.0; 6];
    let buy_all = [0.0, 0.5, 0.0, 0.0, 0.0, 0.0];

    engine
      .step_bar(
        1,
        1,
        1,
        false,
        &sell_all,
        &buy_all,
        None,
        None,
        &prices_all,
        &prices_all,
        None,
        None,
        None,
        None,
        &mut out_actions,
        &mut out_sh,
        &mut out_cash,
        &mut out_assets,
        &mut out_ror,
      )
      .unwrap();
    assert_eq!(engine.shares, vec![500.0, 0.0]);

    let mut rors = vec![0.0; 2];
    engine.holding_rors(&prices_all, 2, &mut rors).unwrap();
    assert!((rors[0] - 0.2).abs() < 1e-9);
    assert_eq!(rors[1], 0.0);

    // Explicit sell + rebalance conflict on bar 2
    let sell_conflict = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    engine
      .step_bar(
        2,
        2,
        2,
        false,
        &sell_conflict,
        &[0.0; 6],
        Some(&[0.5, 0.5]),
        None,
        &prices_all,
        &prices_all,
        None,
        None,
        None,
        None,
        &mut out_actions,
        &mut out_sh,
        &mut out_cash,
        &mut out_assets,
        &mut out_ror,
      )
      .unwrap();
    assert_eq!(engine.shares[0], 0.0);
    assert!(engine.shares[1] > 0.0);
  }

  #[test]
  fn test_adj_cost_price_no_double_ex_rights_and_paid_rights() {
    // Bar 0: dummy, Bar 1: buy @ 10.0 (bw_factor=1.0),
    // Bar 2: div=0.5, trans=0.2 (10送2), raw_close=8.0 -> ex_ref=(10-0.5)/1.2=7.9166667, close=10*(8/ex_ref)=10.105263
    // Bar 3: free rights r_share=0.25, r_price=0.0, raw_close=6.4 -> close stays 10.105263
    // Bar 4: paid rights r_share=0.2, r_price=5.0, raw_close=ex_ref=(6.4+0.2*5)/1.2=6.1666667 -> close=10.105263
    let ts = [0i64, 1, 2, 3, 4];
    let raw_prices = [10.0, 10.0, 8.0, 6.4, (6.4 + 0.2 * 5.0) / 1.2];
    let ex_ref2 = (10.0 - 0.5) / 1.2;
    let c2 = 10.0 * (8.0 / ex_ref2);
    let fw_prices = [10.0, 10.0, c2, c2, c2];
    let div = [0.0, 0.0, 0.5, 0.0, 0.0];
    let trans = [0.0, 0.0, 0.2, 0.0, 0.0];
    let rs = [0.0, 0.0, 0.0, 0.25, 0.2];
    let rp = [0.0, 0.0, 0.0, 0.0, 5.0];
    let buy_sig = [0.5, 0.0, 0.0, 0.0, 0.0];
    let sell_sig = [0.0; 5];

    let market = MarketSlices {
      groups: 1,
      bars: 5,
      ts: &ts,
      price: &raw_prices,
      deal_price: &raw_prices,
      fw_price: Some(&fw_prices),
      limited: None,
      dividend: Some(&div),
      transfer_shares: Some(&trans),
      right_shares: Some(&rs),
      right_price: Some(&rp),
      volume: None,
      amount: None,
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut cfg = SimConfig::default();
    cfg.initial_cash = 20_000.0;

    let mut batch = AccountBatch::new(1, 5, cfg.clone()).unwrap();
    let mut out_assets = vec![0.0; 5];
    let mut out_ror = vec![0.0; 5];
    let mut out_ror_hold = vec![0.0; 5];
    let mut out_actions = vec![0; 5];
    let mut out_action_shares = vec![0.0; 5];

    for t in 1..5 {
      batch
        .apply_corporate_actions_bar(
          t,
          Some(&div),
          Some(&trans),
          Some(&rs),
          Some(&rp),
          Some(&raw_prices),
          Some(&fw_prices),
          Some(&ts),
        )
        .unwrap();
      if t == 2 || t == 3 {
        // After split/div (bar 2) and free rights (bar 3), adj_cost_price MUST stay 10.0!
        assert!((batch.states[0].adj_cost_price - 10.0).abs() < 1e-12);
      }
      batch
        .step_bar(
          t,
          &market,
          &buy_sig,
          &sell_sig,
          &mut out_assets,
          &mut out_ror,
          &mut out_ror_hold,
          &mut out_actions,
          &mut out_action_shares,
        )
        .unwrap();
    }

    // After bar 4 paid rights (r_share=0.2 @ r_price=5.0):
    // Before bar 4: shares = 1000 * 1.2 * 1.25 = 1500, adj_cost_price = 10.0, raw_close_prev = 6.4, f_prev = c2 / 6.4
    // At bar 4: actual_r = 300, new_shares = 1800, f_cur = c2 / raw_prices[4]
    // step_factor = f_cur / f_prev = 6.4 / raw_prices[4]
    let f_cur4 = c2 / raw_prices[4];
    let step_factor4 = 6.4 / raw_prices[4];
    let expected_adj4 = (1500.0 * 10.0 * step_factor4 + 300.0 * 5.0 * f_cur4) / 1800.0;
    assert!((batch.states[0].adj_cost_price - expected_adj4).abs() < 1e-10);
    // And sim_accounts fast-path matches AccountBatch identically
    let (_, snap) = sim_accounts(
      &market,
      &cfg,
      &buy_sig,
      &sell_sig,
      &mut out_assets,
      &mut out_ror,
      &mut out_ror_hold,
      &mut out_actions,
      &mut out_action_shares,
    )
    .unwrap();
    assert!((snap.adj_cost_price[0] - batch.states[0].adj_cost_price).abs() < 1e-12);
  }

  #[test]
  fn test_realism_fee_participation_impact_tick_clamp_divtax_rights() {
    // 1) FeeRule transaction_fee proportional (1 bp buy, 2 bp sell)
    let sched = FeeSchedule::new(vec![FeeRule {
      transaction_fee_buy: 0.0001,
      transaction_fee_sell: 0.0002,
      ..Default::default()
    }]);
    assert!((sched.get(0).buy_fee(10_000.0) - 1.0).abs() < 1e-12);
    assert!((sched.get(0).sell_fee(10_000.0) - 2.0).abs() < 1e-12);

    // 2) Participation cap + sqrt impact + tick rounding + limit clamp
    // impact delta = 0.1 * 0.04 * sqrt(10_000 / 100_000) = 0.0012649 -> 10.0 * 1.0012649 = 10.012649
    // rounded up to tick=0.01 -> 10.02? Wait: ((10.012649/0.01) - 1e-9).ceil() * 0.01 = 10.02
    let p_tick = compute_exec_price(
      10.0,
      true,
      0.0,
      0.1,
      10_000.0,
      Some(100_000.0),
      0.04,
      Some(0.01),
      true,
      Some(10.05),
      Some(9.05),
    );
    assert!((p_tick - 10.02).abs() < 1e-12);

    // Clamping to limit_up_price
    let p_clamp = compute_exec_price(
      10.04,
      true,
      0.005,
      0.0,
      10_040.0,
      None,
      0.02,
      Some(0.01),
      true,
      Some(10.05),
      Some(9.05),
    );
    assert!((p_clamp - 10.05).abs() < 1e-12);

    // 3) Full sim_accounts run with FIFO dividend tax (20% <=30d, 10% 31-365d, 0% >365d) + partial fill
    let day = 86_400i64;
    let base_ts = 1_700_000_000i64;
    // Bar 0: signal; Bar 1: buy 1000 (vol cap 2000*0.5); Bar 2: div 1.0 + sell 200 (15d -> 20% = 40);
    // Bar 3: sell 300 (60d -> 10% = 30); Bar 4: sell 500 (390d -> 0% = 0). Total tax = 70.
    let ts = [
      base_ts,
      base_ts + 10 * day,
      base_ts + 25 * day,
      base_ts + 70 * day,
      base_ts + 400 * day,
    ];
    let price = [10.0; 5];
    let vol = [10_000.0, 2_000.0, 10_000.0, 10_000.0, 10_000.0]; // bar1 vol=2000 -> cap=1000 under vwap*0.5
    let amt = [100_000.0, 20_000.0, 100_000.0, 100_000.0, 100_000.0];
    let div = [0.0, 0.0, 1.0, 0.0, 0.0];
    let trans = [0.0; 5];
    let buy_sig = [0.5, 0.0, 0.0, 0.0, 0.0]; // bar0 signal -> wants ~5000 shares @ 10 on bar 1, capped at 1000
    let sell_sig = [0.0, 0.2, 0.375, 1.0, 0.0]; // bar1 sig -> sell 20% (200) on bar2; bar2 sig -> sell 37.5% of 800 (300) on bar3; bar3 sig -> sell remaining 500 on bar4

    let mut cfg2 = SimConfig::default();
    cfg2.initial_cash = 100_000.0;
    cfg2.exec_mode = ExecMode::NextVwap;
    cfg2.max_participation = Some(0.5);
    cfg2.dividend_tax = true;

    let market = MarketSlices {
      groups: 1,
      bars: 5,
      ts: &ts,
      price: &price,
      deal_price: &price,
      fw_price: None,
      limited: None,
      dividend: Some(&div),
      transfer_shares: Some(&trans),
      right_shares: None,
      right_price: None,
      volume: Some(&vol),
      amount: Some(&amt),
      volatility: None,
      limit_up_price: None,
      limit_down_price: None,
      price_tick: None,
    };
    let mut oa = vec![0.0; 5];
    let mut oror = vec![0.0; 5];
    let mut orh = vec![0.0; 5];
    let mut oact = vec![0; 5];
    let mut osh = vec![0.0; 5];
    let (_tr, snap) = sim_accounts(
      &market, &cfg2, &buy_sig, &sell_sig, &mut oa, &mut oror, &mut orh, &mut oact, &mut osh,
    )
    .unwrap();
    // Bar 1 capped to 1000 shares (partial fill)
    assert_eq!(osh[1], 1000.0);
    assert_eq!(snap.partial_fill_count[0], 1);
    assert!(snap.clipped_order_value[0] > 30_000.0);
    // Sell 200 @ 15d (20% = 40) + Sell 300 @ 60d (10% = 30) + Sell 500 @ 390d (0% = 0) => tax = 70
    assert!((snap.dividend_tax_paid[0] - 70.0).abs() < 1e-6);

    // 4) PortfolioEngine: forfeited rights diagnostics + rebalance_use_signal_price
    let mask = vec![true; 1];
    let rs = [0.0, 0.0, 0.5, 0.0, 0.0];
    let mut pe = PortfolioEngine::new(
      1, 5, 10_000.0, 100, 0.0, 0.0, FeeSchedule::default(), mask, None, None, Some(&rs),
    )
    .unwrap();
    pe.set_realism_config(ExecMode::NextVwap, None, 0.15, 0.0, false, true, true, None)
      .unwrap();
    let tw = [1.0];
    let dp_buy = [10.0];
    let mp_buy = [10.0];
    let mut p_act = vec![0i32; 5];
    let mut p_sh = vec![0.0; 5];
    let mut p_cash = vec![0.0; 5];
    let mut p_asset = vec![0.0; 5];
    let mut p_ror = vec![0.0; 5];
    // Spend all 10_000 -> 1000 shares, cash = 0
    pe.rebalance_step_realism(
      1, 10 * day, &tw, &dp_buy, &mp_buy, Some(&mp_buy), None, None, None, None, None,
      None, None, None, None, None,
      &mut p_act, &mut p_sh, &mut p_cash, &mut p_asset, &mut p_ror,
    )
    .unwrap();
    assert_eq!(pe.shares[0], 1000.0);
    assert!(pe.cash < 1.0);
    // Bar 2: paid rights (r_share=0.5, r_price=8.0, raw_close=12.0) -> needs 4000 cash, has 0 -> forfeited!
    let rp_all = [0.0, 0.0, 8.0, 0.0, 0.0];
    let raw_all = [10.0, 10.0, 12.0, 12.0, 12.0];
    pe.apply_corporate_actions_with_ts(2, 25 * day, None, None, Some(&rs), Some(&rp_all), Some(&raw_all), None);
    assert_eq!(pe.forfeited_rights_events, 1);
    assert!((pe.forfeited_rights_shares - 500.0).abs() < 1e-9);
    let expected_ex = (10.0 + 0.5 * 8.0) / 1.5;
    assert!((pe.forfeited_rights_loss - 500.0 * (expected_ex - 8.0)).abs() < 1e-6);
  }
}
