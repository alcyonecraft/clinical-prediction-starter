# Template R-01: Pure ggplot2 Calibration Curve + Decision Curve Analysis (Zero Fragile Wrappers)
suppressPackageStartupMessages({
  library(ggplot2)
  library(gridExtra)
})

dir.create("examples", showWarnings = FALSE, recursive = TRUE)
set.seed(2026)

n <- 350
age <- pmin(85, pmax(34, rnorm(n, 62, 9.5)))
biomarker <- rnorm(n, 0.2, 1.0)
stage <- sample(1:4, n, replace = TRUE, prob = c(0.28, 0.34, 0.24, 0.14))
lp_full <- -4.1 + 0.042 * age + 0.95 * biomarker + 0.58 * (stage - 1)
p_full <- 1 / (1 + exp(-lp_full))
y <- rbinom(n, 1, p_full)
p_base <- 1 / (1 + exp(-(-3.0 + 0.038 * age + 0.48 * (stage - 1))))

theme_alcyone <- function(base_size = 10.5) {
  theme_classic(base_size = base_size, base_family = "Helvetica") +
    theme(
      text = element_text(colour = "#3A3A3A"),
      axis.line = element_line(colour = "#3A3A3A", linewidth = 0.45),
      axis.ticks = element_line(colour = "#3A3A3A", linewidth = 0.40),
      axis.text = element_text(size = rel(0.95), colour = "#3A3A3A"),
      axis.title = element_text(size = rel(1.07), face = "bold", colour = "#1F2226"),
      legend.background = element_blank(),
      legend.key = element_blank(),
      panel.grid = element_blank()
    )
}

# 1. Quantile-binned Calibration with Wilson/Bootstrap Ribbon
q_breaks <- quantile(p_full, probs = seq(0, 1, length.out = 9))
bins <- cut(p_full, breaks = unique(q_breaks), include.lowest = TRUE)
cal_df <- aggregate(cbind(pred = p_full, obs = y) ~ bins, FUN = mean)
counts <- as.numeric(table(bins))
se <- sqrt(pmax(cal_df$obs * (1 - cal_df$obs), 0.01) / counts)
cal_df$lo <- pmax(0, cal_df$obs - 1.96 * se)
cal_df$hi <- pmin(1, cal_df$obs + 1.96 * se)

p1 <- ggplot(cal_df, aes(x = pred, y = obs)) +
  geom_abline(intercept = 0, slope = 1, linetype = "dashed", colour = "#6C6F78", linewidth = 0.6) +
  geom_ribbon(aes(ymin = lo, ymax = hi), fill = "#C4ECDA", alpha = 0.55) +
  geom_line(colour = "#2F868D", linewidth = 0.95) +
  geom_point(shape = 21, size = 2.6, fill = "#C4ECDA", colour = "#2F868D", stroke = 0.9) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1)) +
  labs(x = "Predicted Probability", y = "Observed Proportion", tag = "A") +
  theme_alcyone() +
  theme(plot.tag = element_text(size = 15, face = "bold", colour = "#1F2226"))

# 2. Decision Curve Analysis (DCA)
th <- seq(0.05, 0.78, by = 0.01)
prev <- mean(y)
calc_nb <- function(prob) {
  sapply(th, function(pt) {
    tp <- sum(prob >= pt & y == 1)
    fp <- sum(prob >= pt & y == 0)
    (tp / n) - (fp / n) * (pt / (1 - pt))
  })
}
dca_df <- rbind(
  data.frame(pt = th, nb = calc_nb(p_full), Strategy = "Full Model"),
  data.frame(pt = th, nb = calc_nb(p_base), Strategy = "Baseline Model"),
  data.frame(pt = th, nb = prev - (1 - prev) * (th / (1 - th)), Strategy = "Treat All"),
  data.frame(pt = th, nb = 0, Strategy = "Treat None")
)
dca_df$Strategy <- factor(dca_df$Strategy, levels = c("Full Model", "Baseline Model", "Treat All", "Treat None"))

p2 <- ggplot(dca_df, aes(x = pt, y = nb, colour = Strategy, linetype = Strategy)) +
  geom_line(linewidth = 0.9) +
  scale_colour_manual(values = c("Full Model" = "#2F868D", "Baseline Model" = "#4B6EB0", "Treat All" = "#C24B56", "Treat None" = "#6C6F78")) +
  scale_linetype_manual(values = c("Full Model" = "solid", "Baseline Model" = "solid", "Treat All" = "dashed", "Treat None" = "dotted")) +
  coord_cartesian(xlim = c(0.05, 0.78), ylim = c(-0.04, max(0.28, prev + 0.03))) +
  labs(x = "Threshold Probability", y = "Net Benefit", tag = "B") +
  theme_alcyone() +
  theme(
    legend.position = c(0.76, 0.80),
    legend.title = element_blank(),
    plot.tag = element_text(size = 15, face = "bold", colour = "#1F2226")
  )

pdf(NULL)
combined <- gridExtra::arrangeGrob(p1, p2, ncol = 2)
dev.off()
ggsave("examples/r_01_calibration_and_dca.png", combined, width = 9.6, height = 4.4, dpi = 400, bg = "white")
ggsave("examples/r_01_calibration_and_dca.pdf", combined, width = 9.6, height = 4.4, device = cairo_pdf)
