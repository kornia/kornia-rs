The f32 Lucas–Kanade tracker adds `BorderMode::Reflect101`. Add a
`Reflect101` arm to exhaustive matches on `BorderMode`. The default remains
`Clamp`, and existing modes keep their sampling behavior.
